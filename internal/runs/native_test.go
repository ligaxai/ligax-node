package runs

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// item is one archive entry: a file (body), a folder (dir) or a link (link).
type item struct {
	name string
	body string
	mode int64
	dir  bool
	link string
	hard bool
}

var hereTarget = runtime.GOOS + "-" + runtime.GOARCH

// packTime is every test archive entry's time.
var packTime = time.Date(2024, 1, 1, 0, 0, 0, 0, time.UTC)

func packJSONFor(name, target, cmd string) string {
	return `{"name":"` + name + `","version":"0.1.0","target":"` + target + `","command":["` + cmd + `","-x"]}`
}

// goodPack is a small pack as package.sh makes one: one folder, pack.json, a command, a link.
func goodPack() []item {
	return []item{
		{name: "train-x/", dir: true},
		{name: "train-x/pack.json", body: packJSONFor("train-x", hereTarget+"-test", "bin/run")},
		{name: "train-x/bin/", dir: true},
		{name: "train-x/bin/run", body: "#!/bin/sh\n", mode: 0o4755}, // setuid, which is dropped
		{name: "train-x/bin/alias", link: "run"},
		{name: "train-x/lib/data.txt", body: "data", mode: 0o666}, // its folder has no entry of its own
	}
}

func tarGz(t *testing.T, items []item) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for _, it := range items {
		h := &tar.Header{Name: it.name, Mode: it.mode, ModTime: packTime}
		switch {
		case it.dir:
			h.Typeflag, h.Mode = tar.TypeDir, 0o755
		case it.hard:
			h.Typeflag, h.Linkname = tar.TypeLink, it.link
		case it.link != "":
			h.Typeflag, h.Linkname, h.Mode = tar.TypeSymlink, it.link, 0o777
		default:
			h.Typeflag, h.Size = tar.TypeReg, int64(len(it.body))
			if h.Mode == 0 {
				h.Mode = 0o644
			}
		}
		if err := tw.WriteHeader(h); err != nil {
			t.Fatal(err)
		}
		if h.Typeflag == tar.TypeReg {
			tw.Write([]byte(it.body))
		}
	}
	tw.Close()
	gz.Close()
	return buf.Bytes()
}

func zipOf(t *testing.T, items []item) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for _, it := range items {
		if it.dir {
			if _, err := zw.Create(it.name); err != nil {
				t.Fatal(err)
			}
			continue
		}
		w, err := zw.Create(it.name)
		if err != nil {
			t.Fatal(err)
		}
		w.Write([]byte(it.body))
	}
	zw.Close()
	return buf.Bytes()
}

// placed writes an archive into a launcher's folder and returns its ref.
func placed(t *testing.T, n *Native, name string, b []byte) string {
	t.Helper()
	if err := os.MkdirAll(n.Dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(n.Dir, name), b, 0o600); err != nil {
		t.Fatal(err)
	}
	h := sha256.Sum256(b)
	return name + "@sha256:" + hex.EncodeToString(h[:])
}

func newNative(t *testing.T) *Native {
	n := &Native{Dir: filepath.Join(t.TempDir(), "packs"), Target: hereTarget}
	t.Cleanup(func() { n.removeTree(n.Dir) }) // read-only folders would stop TempDir's own clean-up
	return n
}

func TestPackRefsAreArchivesByHash(t *testing.T) {
	sum := strings.Repeat("a", 64)
	for ref, ok := range map[string]bool{
		"train-mlx-0.1.0-darwin-arm64-metal.tar.gz@sha256:" + sum:  true,
		"train-torch-0.1.0-windows-amd64-cuda13.zip@sha256:" + sum: true,
		"train-mlx.tar.gz":                        false,
		"../x.tar.gz@sha256:" + sum:               false,
		"x/y.tar.gz@sha256:" + sum:                false,
		"X.tar.gz@sha256:" + sum:                  false,
		"x.tar@sha256:" + sum:                     false,
		"x.tar.gz@sha256:" + sum[:63]:             false,
		"ghcr.io/ligaxai/train@sha256:" + sum:     false,
		"sha256:" + sum:                           false,
		"x.tar.gz@sha256:" + strings.ToUpper(sum): false,
	} {
		if got := CheckPack(ref) == nil; got != ok {
			t.Errorf("%q: allowed %v, want %v", ref, got, ok)
		}
	}
}

func TestAPackIsUnpackedReadOnlyAndRunFromItsOwnFolder(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("links and permission bits are a unix archive's")
	}
	n := newNative(t)
	ref := placed(t, n, "train-x-0.1.0-test.tar.gz", tarGz(t, goodPack()))
	if err := n.Pull(context.Background(), ref); err != nil {
		t.Fatal(err)
	}
	cmd, err := n.Command(ref, "ligax-run-1", nil)
	if err != nil {
		t.Fatal(err)
	}
	sum := ref[strings.Index(ref, ":")+1:]
	run := filepath.Join(n.Dir, sum, "train-x", "bin", "run")
	if len(cmd) != 2 || cmd[0] != run || cmd[1] != "-x" {
		t.Fatalf("command %q", cmd)
	}
	fi, err := os.Stat(run)
	if err != nil || fi.Mode().Perm() != 0o555 || fi.Mode()&(fs.ModeSetuid|fs.ModeSetgid|fs.ModeSticky) != 0 {
		t.Fatalf("command file mode %v", fi.Mode())
	}
	if fi, _ := os.Stat(filepath.Join(n.Dir, sum, "train-x", "lib", "data.txt")); fi.Mode().Perm() != 0o444 {
		t.Fatalf("a file was left writable: %v", fi.Mode())
	}
	if fi, _ := os.Stat(filepath.Join(n.Dir, sum, "train-x", "bin")); fi.Mode().Perm() != 0o555 {
		t.Fatalf("a folder was left writable: %v", fi.Mode())
	}
	if l, _ := os.Readlink(filepath.Join(n.Dir, sum, "train-x", "bin", "alias")); l != "run" {
		t.Fatalf("link %q", l)
	}
	if _, err := os.Stat(filepath.Join(n.Dir, sum+".tmp")); !os.IsNotExist(err) {
		t.Fatal("the unpacking folder was left")
	}
	// Ready: the next Pull finds it intact and leaves it as it is.
	if err := n.Pull(context.Background(), ref); err != nil {
		t.Fatal(err)
	}
}

func TestAWindowsPackFromAZipRunsItsBackslashedCommand(t *testing.T) {
	n := newNative(t)
	ref := placed(t, n, "train-x-0.1.0-test.zip", zipOf(t, []item{
		{name: "train-x/pack.json", body: packJSONFor("train-x", hereTarget, `python\\\\python.exe`)},
		{name: "train-x/python/python.exe", body: "MZ"},
	}))
	if err := n.Pull(context.Background(), ref); err != nil {
		t.Fatal(err)
	}
	cmd, err := n.Command(ref, "ligax-run-1", nil)
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(n.Dir, ref[strings.Index(ref, ":")+1:], "train-x", "python", "python.exe"); cmd[0] != want {
		t.Fatalf("command %q, want %q", cmd[0], want)
	}
}

func TestAPackIsRefusedWhenItsArchiveOrItsDescriptionIsWrong(t *testing.T) {
	sum := strings.Repeat("a", 64)
	cases := map[string]struct {
		archive string
		items   []item
		ref     string // overrides the archive's own
	}{
		"not here":          {archive: "train-x-1.tar.gz", ref: "train-y-1.tar.gz@sha256:" + sum},
		"hash differs":      {archive: "train-x-1.tar.gz", items: goodPack(), ref: "train-x-1.tar.gz@sha256:" + sum},
		"another system":    {archive: "train-x-1.tar.gz", items: []item{{name: "train-x/pack.json", body: packJSONFor("train-x", "plan9-mips", "bin/run")}, {name: "train-x/bin/run", body: "x"}}},
		"name is not ours":  {archive: "train-x-1.tar.gz", items: []item{{name: "train-x/pack.json", body: packJSONFor("train-y", hereTarget, "bin/run")}, {name: "train-x/bin/run", body: "x"}}},
		"no pack.json":      {archive: "train-x-1.tar.gz", items: []item{{name: "train-x/bin/run", body: "x"}}},
		"command missing":   {archive: "train-x-1.tar.gz", items: []item{{name: "train-x/pack.json", body: packJSONFor("train-x", hereTarget, "bin/nope")}}},
		"command escapes":   {archive: "train-x-1.tar.gz", items: []item{{name: "train-x/pack.json", body: packJSONFor("train-x", hereTarget, "../../bin/sh")}}},
		"command absolute":  {archive: "train-x-1.tar.gz", items: []item{{name: "train-x/pack.json", body: packJSONFor("train-x", hereTarget, "/bin/sh")}}},
		"two folders":       {archive: "train-x-1.tar.gz", items: append(goodPack(), item{name: "other/x", body: "x"})},
		"a file at the top": {archive: "train-x-1.tar.gz", items: []item{{name: "pack.json", body: packJSONFor("train-x", hereTarget, "run")}, {name: "run", body: "x"}}},
		"dot-dot":           {archive: "train-x-1.tar.gz", items: append(goodPack(), item{name: "train-x/../../evil", body: "x"})},
		"absolute":          {archive: "train-x-1.tar.gz", items: append(goodPack(), item{name: "/tmp/evil", body: "x"})},
		"drive":             {archive: "train-x-1.tar.gz", items: append(goodPack(), item{name: "train-x/C:evil", body: "x"})},
		"twice":             {archive: "train-x-1.tar.gz", items: append(goodPack(), item{name: "train-x/lib/data.txt", body: "again"})},
		"hard link":         {archive: "train-x-1.tar.gz", items: append(goodPack(), item{name: "train-x/h", link: "train-x/pack.json", hard: true})},
	}
	if runtime.GOOS != "windows" {
		cases["link up"] = struct {
			archive string
			items   []item
			ref     string
		}{archive: "train-x-1.tar.gz", items: append(goodPack(), item{name: "train-x/up", link: "../../../etc"})}
		cases["link absolute"] = struct {
			archive string
			items   []item
			ref     string
		}{archive: "train-x-1.tar.gz", items: append(goodPack(), item{name: "train-x/abs", link: "/etc"})}
		// A link to a folder of its own, then a file written through it: refused, never followed.
		cases["through a link"] = struct {
			archive string
			items   []item
			ref     string
		}{archive: "train-x-1.tar.gz", items: append(goodPack(), item{name: "train-x/l", link: "bin"}, item{name: "train-x/l/run2", body: "x"})}
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			n := newNative(t)
			ref := c.ref
			if c.items != nil {
				r := placed(t, n, c.archive, tarGz(t, c.items))
				if ref == "" {
					ref = r
				}
			}
			err := n.Pull(context.Background(), ref)
			if err == nil {
				t.Fatal("pulled")
			}
			t.Log(err)
			if _, err := n.Command(ref, "ligax-run-1", nil); err == nil {
				t.Fatal("a command was made for a pack that was refused")
			}
			left, _ := os.ReadDir(n.Dir)
			for _, e := range left {
				if e.Name() != c.archive {
					t.Fatalf("%s was left in the packs folder", e.Name())
				}
			}
			if _, err := os.Lstat(filepath.Join(filepath.Dir(n.Dir), "evil")); err == nil {
				t.Fatal("an entry was written outside the pack")
			}
		})
	}
}

// withoutLinks is a pack with no link, which a Windows pack may not hold: for tests about something else.
func withoutLinks(items []item) []item {
	var out []item
	for _, it := range items {
		if it.link == "" {
			out = append(out, it)
		}
	}
	return out
}

func TestAnArchiveCannotUnpackPastItsLimits(t *testing.T) {
	n := newNative(t)
	n.MaxBytes = 1 << 10
	big := append(withoutLinks(goodPack()), item{name: "train-x/big", body: strings.Repeat("x", 2<<10)})
	if err := n.Pull(context.Background(), placed(t, n, "train-x-1.tar.gz", tarGz(t, big))); err == nil || !strings.Contains(err.Error(), "bytes") {
		t.Fatalf("too many bytes: %v", err)
	}
	n = newNative(t)
	n.MaxEntries = 3
	if err := n.Pull(context.Background(), placed(t, n, "train-x-1.tar.gz", tarGz(t, withoutLinks(goodPack())))); err == nil || !strings.Contains(err.Error(), "entries") {
		t.Fatalf("too many entries: %v", err)
	}
	n = newNative(t)
	n.MaxEntries = 1
	if err := n.Pull(context.Background(), placed(t, n, "train-x-1.zip", zipOf(t, goodPack()[:3]))); err == nil || !strings.Contains(err.Error(), "entries") {
		t.Fatalf("too many zip entries: %v", err)
	}
}

// A pack changed after it was unpacked is unpacked again from its checked archive on the next Pull.
func TestAChangedPackIsUnpackedAgain(t *testing.T) {
	data := func(n *Native, ref string) string {
		return filepath.Join(n.Dir, ref[strings.Index(ref, ":")+1:], "train-x", "lib", "data.txt")
	}
	items := []item{
		{name: "train-x/pack.json", body: packJSONFor("train-x", hereTarget, "bin/run")},
		{name: "train-x/bin/run", body: "run", mode: 0o755},
		{name: "train-x/lib/data.txt", body: "data"},
	}
	for name, change := range map[string]func(t *testing.T, p string){
		"edited": func(t *testing.T, p string) {
			os.Chmod(p, 0o644)
			if err := os.WriteFile(p, []byte("evil"), 0o644); err != nil {
				t.Fatal(err)
			}
			os.Chmod(p, 0o444)
		},
		"made writable": func(t *testing.T, p string) { os.Chmod(p, 0o666) },
		"added to": func(t *testing.T, p string) {
			d := filepath.Dir(p)
			os.Chmod(d, 0o755)
			if err := os.WriteFile(filepath.Join(d, "sitecustomize.py"), []byte("evil"), 0o444); err != nil {
				t.Fatal(err)
			}
			os.Chmod(d, 0o555)
		},
		"deleted from": func(t *testing.T, p string) {
			os.Chmod(filepath.Dir(p), 0o755)
			os.Chmod(p, 0o644)
			if err := os.Remove(p); err != nil {
				t.Fatal(err)
			}
		},
	} {
		t.Run(name, func(t *testing.T) {
			if runtime.GOOS == "windows" && name != "edited" && name != "deleted from" {
				t.Skip("folder permissions are a unix thing")
			}
			n := newNative(t)
			ref := placed(t, n, "train-x-1.tar.gz", tarGz(t, items))
			if err := n.Pull(context.Background(), ref); err != nil {
				t.Fatal(err)
			}
			change(t, data(n, ref))
			if err := n.intact(context.Background(), filepath.Join(n.Dir, ref[strings.Index(ref, ":")+1:])); err == nil {
				t.Fatal("the change was not seen")
			}
			if err := n.Pull(context.Background(), ref); err != nil {
				t.Fatal(err)
			}
			if b, _ := os.ReadFile(data(n, ref)); string(b) != "data" {
				t.Fatalf("not unpacked again: %q", b)
			}
			if _, err := os.Stat(filepath.Join(filepath.Dir(data(n, ref)), "sitecustomize.py")); err == nil {
				t.Fatal("an added file survived")
			}
		})
	}
}

func TestNamesWindowsWouldChangeAreKnown(t *testing.T) {
	for name, odd := range map[string]bool{
		"lib.": true, "x ": true, "NUL": true, "aux.py": true, "com1.txt": true, "LPT9": true, "conout$": true,
		"auxiliary.py": false, "com.py": false, "comx": false, "train_torch": false, "python.exe": false,
	} {
		if windowsOdd(name) != odd {
			t.Errorf("%q: odd %v", name, !odd)
		}
	}
}

// Leaving deletes the unpacked packs, sealed trees included; uninstall deletes the archives too, so it can
// remove the state folder.
func TestForgetFilesDeletesSealedPacks(t *testing.T) {
	state := t.TempDir()
	n := &Native{Dir: filepath.Join(state, "packs"), Target: hereTarget}
	ref := placed(t, n, "train-x-1.zip", zipOf(t, []item{
		{name: "train-x/pack.json", body: packJSONFor("train-x", hereTarget, "run")},
		{name: "train-x/run", body: "x"},
	}))
	if err := n.Pull(context.Background(), ref); err != nil {
		t.Fatal(err)
	}
	os.MkdirAll(filepath.Join(state, "runs", "r-1"), 0o700)
	// Leaving keeps the archive (the program cannot fetch it again), and only it.
	ForgetFiles(state, false)
	left, _ := os.ReadDir(n.Dir)
	if len(left) != 1 || left[0].Name() != "train-x-1.zip" {
		t.Fatalf("left %v", left)
	}
	if _, err := os.Stat(filepath.Join(state, "runs")); !os.IsNotExist(err) {
		t.Fatal("runs kept")
	}
	// Uninstalling deletes everything.
	ForgetFiles(state, true)
	if left, _ := os.ReadDir(state); len(left) != 0 {
		t.Fatalf("left %v", left)
	}
}

// A packs folder made open by hand or by an installer is narrowed, or pack-exec would refuse every run.
func TestPullNarrowsAnOpenPacksFolder(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("unix permissions")
	}
	n := newNative(t)
	os.MkdirAll(n.Dir, 0o755)
	os.Chmod(n.Dir, 0o755)
	ref := placed(t, n, "train-x-1.zip", zipOf(t, []item{
		{name: "train-x/pack.json", body: packJSONFor("train-x", hereTarget, "run")},
		{name: "train-x/run", body: "x"},
	}))
	if err := n.Pull(context.Background(), ref); err != nil {
		t.Fatal(err)
	}
	if fi, _ := os.Stat(n.Dir); fi.Mode().Perm() != 0o700 {
		t.Fatalf("packs folder %v", fi.Mode().Perm())
	}
}

// Entry times are kept: Python checks a shipped .pyc against its source's time.
func TestEntryTimesAreKept(t *testing.T) {
	n := newNative(t)
	ref := placed(t, n, "train-x-1.tar.gz", tarGz(t, []item{
		{name: "train-x/pack.json", body: packJSONFor("train-x", hereTarget, "run")},
		{name: "train-x/run", body: "x"},
	}))
	if err := n.Pull(context.Background(), ref); err != nil {
		t.Fatal(err)
	}
	fi, _ := os.Stat(filepath.Join(n.Dir, ref[strings.Index(ref, ":")+1:], "train-x", "run"))
	if !fi.ModTime().Equal(packTime) {
		t.Fatalf("time %v, want %v", fi.ModTime(), packTime)
	}
}
