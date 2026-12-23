package runs

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

// packRef names a native pack (a Mac or Windows machine, where packs run without containers): the release
// archive's file name and its sha256, `<archive>@sha256:<64 hex>`. As with an image digest, the hash, not the
// name, decides what runs.
var packRef = regexp.MustCompile(`^([a-z0-9][a-z0-9._-]{0,127}\.(tar\.gz|zip))@sha256:([0-9a-f]{64})$`)

// CheckPack says whether ref may name a native pack.
func CheckPack(ref string) error {
	if !packRef.MatchString(ref) {
		return errors.New("a pack must be named by its archive and hash: <name>-<version>-<target>.tar.gz@sha256:<64 hex> (or .zip)")
	}
	return nil
}

// runName is a run's name as work.go makes it; it becomes a file name here, so nothing else is taken.
var runName = regexp.MustCompile(`^[a-z0-9][a-z0-9-]{0,63}$`)

// Limits on one archive's contents, so a broken or hostile archive cannot fill the disk. The Windows
// train-torch pack, the largest, holds about 30,000 entries and under 10 GB.
const (
	defaultMaxPackBytes   = 32 << 30
	defaultMaxPackEntries = 400_000
)

// Native runs packs as this program's own user, without a container (M9): a Mac's MLX trainer and Windows'
// CUDA trainer. The archive is in Dir, put there by the installer, fetched by Download from the release
// address when the signed release list names it, or put there by hand on a test machine. Each pack is checked by its archive's
// hash, unpacked once into Dir/<hash>, and made read-only; every Pull checks the unpacked tree file by file
// against the manifest written when it was unpacked, and unpacks it again when anything differs.
//
// A native pack has no container around it. On a Mac pack-exec starts it in a sandbox: no network, no
// writing outside the run's output folder and the temp folder, and nothing of the program's state folder or
// the person's home folder but the pack and the run's own folders (native_darwin.go). On Windows it runs as
// the program's service account, with that account's rights and network (R6a.7). No memory cap holds it on
// a Mac (Windows puts it in a Job Object with one, engine.Pack.MemoryLimit). The packs are LigaX's own,
// signed releases; the memory guard (R1.11) still watches the machine.
type Native struct {
	Dir string // <state>/packs
	// Exe is this program. On a Mac each pack starts through `Exe pack-exec`, which writes the pack's pid
	// and start time to a file before it becomes the pack, so a pack left by a program that was killed can
	// be ended by the next one. Empty: packs start directly (Windows, where the Job Object ends them; tests).
	Exe string
	// Target is the system a pack must be built for, GOOS-GOARCH; a pack's target names it, then its build
	// (darwin-arm64-metal, windows-amd64-cuda13).
	Target     string
	MaxBytes   int64
	MaxEntries int
	// Download fetches an archive the machine does not have yet into dest, from the release address
	// (release.Holder.Download). Nil: Pull never downloads, and the archive must already be in Dir (a test
	// machine, or the installer put it there). What it fetched is checked by hash before it is unpacked.
	Download func(ctx context.Context, archive, sum, dest string) error
	// confined: packs must start through pack-exec (a Mac); without Exe none starts.
	confined bool

	mu sync.Mutex
}

// NewNative is the launcher for this machine's packs, under the program's state folder.
func NewNative(stateDir string) *Native {
	exe := ""
	if runtime.GOOS == "darwin" {
		exe, _ = os.Executable()
	}
	return &Native{Dir: filepath.Join(stateDir, "packs"), Exe: exe, Target: runtime.GOOS + "-" + runtime.GOARCH,
		confined: runtime.GOOS == "darwin"}
}

// packJSON is the pack's own description of itself, at the top of its folder.
type packJSON struct {
	Name    string   `json:"name"`
	Version string   `json:"version"`
	Target  string   `json:"target"`
	Command []string `json:"command"`
}

// manifest is what was unpacked: every entry under the pack's folder, so a later change is found.
type manifest struct {
	Root  string           `json:"root"` // the archive's one top folder, the pack's own name
	Files map[string]entry `json:"files"`
}

type entry struct {
	Type   string      `json:"t"` // f, d or l
	Size   int64       `json:"size,omitempty"`
	SHA256 string      `json:"sha256,omitempty"`
	Link   string      `json:"link,omitempty"`
	Perm   fs.FileMode `json:"perm,omitempty"`
}

func (n *Native) maxBytes() int64 {
	if n.MaxBytes > 0 {
		return n.MaxBytes
	}
	return defaultMaxPackBytes
}

func (n *Native) maxEntries() int {
	if n.MaxEntries > 0 {
		return n.MaxEntries
	}
	return defaultMaxPackEntries
}

// Pull makes the pack ready to run: its archive checked by hash and unpacked, or its unpacked folder
// checked against its manifest.
func (n *Native) Pull(ctx context.Context, ref string) error {
	m := packRef.FindStringSubmatch(ref)
	if m == nil {
		return CheckPack(ref)
	}
	archive, sum := m[1], m[3]
	n.mu.Lock()
	defer n.mu.Unlock()
	if err := os.MkdirAll(n.Dir, 0o700); err != nil {
		return err
	}
	// Narrowed when it was made wider (an installer's mkdir -p): pack-exec refuses a folder others can open.
	if err := os.Chmod(n.Dir, 0o700); err != nil {
		return err
	}
	dest := filepath.Join(n.Dir, sum)
	if err := n.intact(ctx, dest); err == nil {
		return nil
	} else if ctx.Err() != nil {
		return ctx.Err()
	} else if _, statErr := os.Lstat(dest); statErr == nil {
		// Changed since it was unpacked (or never finished): it is unpacked again from the checked archive.
		n.removeTree(dest)
	}
	src := filepath.Join(n.Dir, archive)
	if _, err := os.Lstat(src); errors.Is(err, fs.ErrNotExist) && n.Download != nil {
		if err := n.Download(ctx, archive, sum, src); err != nil {
			return err
		}
	}
	if err := hashFile(ctx, src, sum); err != nil {
		if ctx.Err() != nil || n.Download == nil {
			return err
		}
		// An archive that is not the one named (a broken copy, an older one by the same name): fetched
		// once more, or every later Pull would fail on the same file.
		_ = os.Remove(src)
		if derr := n.Download(ctx, archive, sum, src); derr != nil {
			return derr
		}
		if err := hashFile(ctx, src, sum); err != nil {
			return err
		}
	}
	tmp := dest + ".tmp"
	n.removeTree(tmp)
	if err := os.Mkdir(tmp, 0o700); err != nil {
		return err
	}
	man, err := n.unpack(ctx, src, tmp)
	if err == nil {
		err = n.checkPack(tmp, archive, man)
	}
	if err == nil {
		err = seal(tmp, man)
	}
	if err == nil {
		err = writeManifest(dest+".manifest", man)
	}
	if err == nil {
		err = os.Rename(tmp, dest)
	}
	if err != nil {
		n.removeTree(tmp)
		return err
	}
	return nil
}

// Serving is what a serving pack (or a server's selftest) needs beyond Command, chosen by the program, never
// by the pack or its pack.json. Port is where it answers, on 127.0.0.1 (the serve request's port); Inner is a
// server it runs behind its own (serve-llamacpp's llama-server).
type Serving struct {
	Port  int
	Inner bool
}

func (s Serving) check() error {
	if s.Port != 0 && (s.Port < 1024 || s.Port > 65535) {
		return fmt.Errorf("port %d is not a user port", s.Port)
	}
	return nil
}

// Command is pack.json's command, found inside the pack's folder. A native pack sees the machine's own
// paths; on a Mac the mounts are the only folders of the program's own it may open (pack-exec's sandbox),
// and it has no network.
func (n *Native) Command(ref, name string, mounts []Mount) ([]string, error) {
	return n.command(ref, name, mounts, Serving{})
}

// ServeCommand is Command for a pack that serves, or a server's selftest. On a Mac the pack still binds
// nothing: pack-exec opens 127.0.0.1:Port itself, outside the sandbox, and passes it down (LIGAX_LISTEN_FD),
// and with Inner names a Unix socket for the server behind it (LIGAX_INNER_SOCKET), the one socket the
// sandbox lets it open. A TCP port in the sandbox could be bound on every address, and a connection taken
// there kept after the listener is gone (engine/SPEC.md). On Windows there is no sandbox (R6a.7) and this
// command is the pack's own: the serve path opens the port (OpenServePort, handed down as
// engine.Pack.Listener) and names the inner socket (InnerSocket, as LIGAX_INNER_SOCKET) itself, so the pack
// binds no TCP port (from lane 1's M5; until then no Windows machine serves); CheckListening checks both
// systems.
func (n *Native) ServeCommand(ref, name string, mounts []Mount, s Serving) ([]string, error) {
	if s.Port == 0 && !s.Inner {
		return nil, errors.New("a serving pack needs a port or an inner server")
	}
	return n.command(ref, name, mounts, s)
}

func (n *Native) command(ref, name string, mounts []Mount, serving Serving) ([]string, error) {
	if err := serving.check(); err != nil {
		return nil, err
	}
	if n.confined && n.Exe == "" {
		return nil, errors.New("this program's own path cannot be found, so the pack cannot be started in its sandbox")
	}
	m := packRef.FindStringSubmatch(ref)
	if m == nil {
		return nil, CheckPack(ref)
	}
	if !runName.MatchString(name) {
		return nil, fmt.Errorf("not a run name: %q", name)
	}
	dest := filepath.Join(n.Dir, m[3])
	man, err := readManifest(dest + ".manifest")
	if err != nil {
		return nil, errors.New("the pack is not unpacked: " + err.Error())
	}
	pj, err := readPackJSON(filepath.Join(dest, man.Root))
	if err != nil {
		return nil, err
	}
	rel, err := insidePath(pj.Command[0])
	if err != nil {
		return nil, fmt.Errorf("pack.json's command: %w", err)
	}
	if e, ok := man.Files[path.Join(man.Root, rel)]; !ok || e.Type != "f" {
		return nil, fmt.Errorf("pack.json's command %q is not a file in the pack", pj.Command[0])
	}
	cmd := append([]string{filepath.Join(dest, man.Root, filepath.FromSlash(rel))}, pj.Command[1:]...)
	if n.Exe != "" {
		wrap := []string{n.Exe, "pack-exec", n.Dir, name, "--read", dest}
		for _, m := range mounts {
			if m.Write {
				wrap = append(wrap, "--write", m.Path)
			} else {
				wrap = append(wrap, "--read", m.Path)
			}
		}
		if serving.Port != 0 {
			wrap = append(wrap, "--serve", strconv.Itoa(serving.Port))
		}
		if serving.Inner {
			wrap = append(wrap, "--inner")
		}
		cmd = append(append(wrap, "--"), cmd...)
	}
	return cmd, nil
}

// Remove ends a pack of this name left running by a program that was killed (a Mac; see Exe), and forgets
// its pid. A pack this program started itself is ended by the engine (work.go's run.Kill).
func (n *Native) Remove(name string) {
	if !runName.MatchString(name) {
		return
	}
	p := pidPath(n.Dir, name)
	killRecorded(p)
	_ = os.Remove(p)
}

// RemoveOwned is Remove: a Native launcher's pid files are in this program's own folder, so a pack of the
// name used before 0.1.11 (Manager.removeLegacy) is always this program's.
func (n *Native) RemoveOwned(name, _ string) { n.Remove(name) }

func pidPath(dir, name string) string { return filepath.Join(dir, "run-"+name+".pid") }

// hashFile checks a file's sha256, reading it as a stream.
func hashFile(ctx context.Context, p, want string) error {
	f, err := os.Open(p)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("the pack's archive %s is not on this machine", filepath.Base(p))
		}
		return err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, ctxReader{ctx, f}); err != nil {
		return err
	}
	if hex.EncodeToString(h.Sum(nil)) != want {
		return fmt.Errorf("the pack's archive %s does not match its hash", filepath.Base(p))
	}
	return nil
}

// unpacker writes an archive's entries under root, refusing anything that would land outside it.
type unpacker struct {
	root    string
	man     manifest
	budget  int64 // bytes still allowed
	limit   int64 // bytes allowed in all
	entries int
	max     int
}

func (n *Native) unpack(ctx context.Context, src, root string) (manifest, error) {
	u := &unpacker{root: root, man: manifest{Files: map[string]entry{}}, budget: n.maxBytes(), limit: n.maxBytes(), max: n.maxEntries()}
	var err error
	if strings.HasSuffix(src, ".zip") {
		err = u.zip(ctx, src)
	} else {
		err = u.tar(ctx, src)
	}
	return u.man, err
}

func (u *unpacker) tar(ctx context.Context, src string) error {
	f, err := os.Open(src)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return fmt.Errorf("the pack's archive is not a gzip file: %w", err)
	}
	tr := tar.NewReader(gz)
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		h, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return fmt.Errorf("the pack's archive is damaged: %w", err)
		}
		switch h.Typeflag {
		case tar.TypeDir:
			err = u.dir(h.Name)
		case tar.TypeReg:
			err = u.file(h.Name, fs.FileMode(h.Mode), h.ModTime, tr)
		case tar.TypeSymlink:
			err = u.link(h.Name, h.Linkname)
		default:
			err = fmt.Errorf("%q is a kind of entry a pack may not hold", h.Name)
		}
		if err != nil {
			return err
		}
	}
}

func (u *unpacker) zip(ctx context.Context, src string) error {
	z, err := zip.OpenReader(src)
	if err != nil {
		return fmt.Errorf("the pack's archive is not a zip file: %w", err)
	}
	defer z.Close()
	if len(z.File) > u.max {
		return fmt.Errorf("the pack's archive holds more than %d entries", u.max)
	}
	for _, f := range z.File {
		if err := ctx.Err(); err != nil {
			return err
		}
		mode := f.Mode()
		switch {
		case mode.IsDir():
			err = u.dir(f.Name)
		case mode.IsRegular():
			err = u.zipFile(f, mode)
		case mode&fs.ModeSymlink != 0:
			err = u.zipLink(f)
		default:
			err = fmt.Errorf("%q is a kind of entry a pack may not hold", f.Name)
		}
		if err != nil {
			return err
		}
	}
	return nil
}

func (u *unpacker) zipFile(f *zip.File, mode fs.FileMode) error {
	r, err := f.Open()
	if err != nil {
		return fmt.Errorf("the pack's archive is damaged: %w", err)
	}
	defer r.Close()
	return u.file(f.Name, mode, f.Modified, r)
}

func (u *unpacker) zipLink(f *zip.File) error {
	r, err := f.Open()
	if err != nil {
		return err
	}
	defer r.Close()
	b, err := io.ReadAll(io.LimitReader(r, 1024))
	if err != nil {
		return err
	}
	return u.link(f.Name, string(b))
}

// place checks an entry's name and makes sure nothing on its way is a link: an entry is written only
// through real folders under root, so a link the archive made earlier cannot carry it elsewhere.
func (u *unpacker) place(name string) (string, string, error) {
	u.entries++
	if u.entries > u.max {
		return "", "", fmt.Errorf("the pack's archive holds more than %d entries", u.max)
	}
	rel, err := insidePath(name)
	if err != nil {
		return "", "", fmt.Errorf("entry %q: %w", name, err)
	}
	if strings.HasPrefix(path.Base(rel), "._") {
		// What a Mac's tar adds for extended attributes unless COPYFILE_DISABLE=1: never part of a pack.
		return "", "", fmt.Errorf("entry %q is macOS metadata; the pack was archived without COPYFILE_DISABLE=1", name)
	}
	top, _, _ := strings.Cut(rel, "/")
	if u.man.Root == "" {
		u.man.Root = top
	} else if top != u.man.Root {
		return "", "", errors.New("the pack's archive must hold one folder, the pack's own")
	}
	parts := strings.Split(rel, "/")
	p := u.root
	for _, part := range parts[:len(parts)-1] {
		p = filepath.Join(p, part)
		fi, err := os.Lstat(p)
		if errors.Is(err, os.ErrNotExist) {
			if err := os.Mkdir(p, 0o700); err != nil {
				return "", "", err
			}
			u.man.Files[relOf(u.root, p)] = entry{Type: "d"}
			continue
		}
		if err != nil {
			return "", "", err
		}
		if !fi.IsDir() {
			return "", "", fmt.Errorf("entry %q goes through something that is not a folder", name)
		}
	}
	return rel, filepath.Join(u.root, filepath.FromSlash(rel)), nil
}

func (u *unpacker) dir(name string) error {
	rel, p, err := u.place(name)
	if err != nil {
		return err
	}
	fi, err := os.Lstat(p)
	if err == nil {
		if !fi.IsDir() {
			return fmt.Errorf("entry %q is in the archive twice", name)
		}
		return nil
	}
	if err := os.Mkdir(p, 0o700); err != nil {
		return err
	}
	u.man.Files[rel] = entry{Type: "d"}
	return nil
}

func (u *unpacker) file(name string, mode fs.FileMode, mtime time.Time, r io.Reader) error {
	rel, p, err := u.place(name)
	if err != nil {
		return err
	}
	// O_EXCL: a name twice in the archive, or a link in the file's place, is refused, never written through.
	f, err := os.OpenFile(p, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return fmt.Errorf("entry %q: %w", name, err)
	}
	h := sha256.New()
	size, err := io.Copy(io.MultiWriter(f, h), io.LimitReader(r, u.budget+1))
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return fmt.Errorf("entry %q: %w", name, err)
	}
	if size > u.budget {
		return fmt.Errorf("the pack's archive unpacks to more than %d bytes", u.limit)
	}
	u.budget -= size
	if !mtime.IsZero() {
		// The archive's own time: Python checks a shipped .pyc against its source's time, and a sealed pack
		// cannot take a new one.
		if err := os.Chtimes(p, mtime, mtime); err != nil {
			return err
		}
	}
	u.man.Files[rel] = entry{Type: "f", Size: size, SHA256: hex.EncodeToString(h.Sum(nil)), Perm: packPerm(mode)}
	return nil
}

// link makes a symbolic link that can only point down from its own folder: no absolute target and no
// "..". Since nothing on any entry's way is a link (place), every link then stays inside the pack.
func (u *unpacker) link(name, target string) error {
	if runtime.GOOS == "windows" {
		// Windows packs hold none: the service's account may not make links, and Windows would store the
		// target with backslashes, unlike the manifest.
		return fmt.Errorf("entry %q is a link; a Windows pack may not hold links", name)
	}
	rel, p, err := u.place(name)
	if err != nil {
		return err
	}
	if _, err := insidePath(target); err != nil || target != strings.TrimSuffix(path.Clean(target), "/") {
		return fmt.Errorf("link %q points outside its own folder", name)
	}
	if err := os.Symlink(target, p); err != nil {
		return fmt.Errorf("entry %q: %w", name, err)
	}
	u.man.Files[rel] = entry{Type: "l", Link: target}
	return nil
}

// insidePath checks a path from an archive or a pack.json: relative, with forward slashes (a Windows
// pack.json's backslashes are read as slashes), and no "..", drive, or stream name.
func insidePath(name string) (string, error) {
	name = strings.ReplaceAll(name, `\`, "/")
	if name == "" || strings.HasPrefix(name, "/") || strings.ContainsAny(name, ":\x00") {
		return "", errors.New("not a relative path")
	}
	for _, part := range strings.Split(strings.TrimSuffix(name, "/"), "/") {
		if part == ".." {
			return "", errors.New(`".." is not allowed`)
		}
	}
	clean := path.Clean(name)
	if clean == "." || strings.HasPrefix(clean, "../") {
		return "", errors.New("not a path inside the pack")
	}
	if runtime.GOOS == "windows" {
		for _, part := range strings.Split(clean, "/") {
			if windowsOdd(part) {
				return "", fmt.Errorf("%q is not a name Windows keeps as written", part)
			}
		}
	}
	return clean, nil
}

// windowsOdd is a name Windows would change or read as a device: ending in a dot or a space, or a
// reserved device name with any extension (NUL, aux.py).
func windowsOdd(part string) bool {
	if strings.HasSuffix(part, ".") || strings.HasSuffix(part, " ") {
		return true
	}
	base, _, _ := strings.Cut(strings.ToUpper(part), ".")
	switch strings.TrimRight(base, " ") {
	case "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$":
		return true
	}
	if len(base) == 4 && (strings.HasPrefix(base, "COM") || strings.HasPrefix(base, "LPT")) && base[3] >= '0' && base[3] <= '9' {
		return true
	}
	return false
}

// packPerm keeps only the read and run bits: no setuid, setgid or sticky, and no writing (the tree is
// read-only once unpacked). The owner may always read.
func packPerm(mode fs.FileMode) fs.FileMode { return (mode.Perm() &^ 0o222) | 0o400 }

func relOf(root, p string) string {
	r, _ := filepath.Rel(root, p)
	return filepath.ToSlash(r)
}

// checkPack reads the unpacked pack.json: its name is the archive's folder and the start of the archive's
// name, its target is this machine's system, and its command is a file in the pack.
func (n *Native) checkPack(root, archive string, man manifest) error {
	if man.Root == "" {
		return errors.New("the pack's archive is empty")
	}
	if e, ok := man.Files[man.Root]; !ok || e.Type != "d" {
		return errors.New("the pack's archive must hold one folder, the pack's own")
	}
	pj, err := readPackJSON(filepath.Join(root, man.Root))
	if err != nil {
		return err
	}
	if pj.Name != man.Root || !strings.HasPrefix(archive, pj.Name+"-") {
		return fmt.Errorf("pack.json names %q, which is not the archive's pack", pj.Name)
	}
	if pj.Target != n.Target && !strings.HasPrefix(pj.Target, n.Target+"-") {
		return fmt.Errorf("the pack is built for %s, not for this machine (%s)", pj.Target, n.Target)
	}
	rel, err := insidePath(pj.Command[0])
	if err != nil {
		return fmt.Errorf("pack.json's command: %w", err)
	}
	if e, ok := man.Files[path.Join(man.Root, rel)]; !ok || e.Type != "f" {
		return fmt.Errorf("pack.json's command %q is not a file in the pack", pj.Command[0])
	}
	return nil
}

func readPackJSON(dir string) (*packJSON, error) {
	b, err := os.ReadFile(filepath.Join(dir, "pack.json"))
	if err != nil {
		return nil, errors.New("the pack has no pack.json")
	}
	var pj packJSON
	if err := json.Unmarshal(b, &pj); err != nil {
		return nil, errors.New("the pack's pack.json cannot be read")
	}
	if pj.Name == "" || pj.Target == "" || len(pj.Command) == 0 || pj.Command[0] == "" {
		return nil, errors.New("the pack's pack.json lacks its name, target or command")
	}
	return &pj, nil
}

// seal makes the unpacked tree read-only: files to their pack permissions, folders last and deepest first.
func seal(root string, man manifest) error {
	var dirs []string
	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		switch {
		case d.Type()&fs.ModeSymlink != 0:
		case d.IsDir():
			dirs = append(dirs, p)
		default:
			// unpack wrote the file 0600; its pack permissions were kept in the manifest.
			return os.Chmod(p, man.Files[relOf(root, p)].Perm)
		}
		return nil
	})
	if err != nil {
		return err
	}
	for i := len(dirs) - 1; i >= 0; i-- {
		if err := os.Chmod(dirs[i], 0o555); err != nil {
			return err
		}
	}
	return nil
}

// intact checks an unpacked pack against its manifest: every entry there with the same kind, size,
// hash, link and permissions, and nothing more (a file added to a Python folder could run).
func (n *Native) intact(ctx context.Context, dest string) error {
	man, err := readManifest(dest + ".manifest")
	if err != nil {
		return err
	}
	seen := 0
	err = filepath.WalkDir(dest, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if p == dest {
			return nil
		}
		rel := relOf(dest, p)
		want, ok := man.Files[rel]
		if !ok {
			return fmt.Errorf("%s was added", rel)
		}
		seen++
		fi, err := d.Info()
		if err != nil {
			return err
		}
		switch want.Type {
		case "d":
			if !fi.IsDir() {
				return fmt.Errorf("%s changed", rel)
			}
		case "l":
			if fi.Mode()&fs.ModeSymlink == 0 {
				return fmt.Errorf("%s changed", rel)
			}
			if t, err := os.Readlink(p); err != nil || t != want.Link {
				return fmt.Errorf("%s changed", rel)
			}
		default:
			if !fi.Mode().IsRegular() || fi.Size() != want.Size || fi.Mode().Perm()&0o222 != 0 {
				return fmt.Errorf("%s changed", rel)
			}
			if runtime.GOOS != "windows" && fi.Mode().Perm() != want.Perm {
				return fmt.Errorf("%s changed", rel)
			}
			if sumFile(ctx, p) != want.SHA256 {
				return fmt.Errorf("%s changed", rel)
			}
		}
		return nil
	})
	if err != nil {
		return err
	}
	if seen != len(man.Files) {
		return errors.New("files are missing")
	}
	return nil
}

func sumFile(ctx context.Context, p string) string {
	f, err := os.Open(p)
	if err != nil {
		return ""
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, ctxReader{ctx, f}); err != nil {
		return ""
	}
	return hex.EncodeToString(h.Sum(nil))
}

func readManifest(p string) (*manifest, error) {
	b, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	var man manifest
	if err := json.Unmarshal(b, &man); err != nil || man.Root == "" || len(man.Files) == 0 {
		return nil, errors.New("its manifest is damaged")
	}
	return &man, nil
}

func writeManifest(p string, man manifest) error {
	b, err := json.Marshal(man)
	if err != nil {
		return err
	}
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

// removeTree deletes a sealed tree: its folders are made writable again first, or nothing in them could go.
func (n *Native) removeTree(p string) {
	_ = filepath.WalkDir(p, func(q string, d fs.DirEntry, err error) error {
		if err == nil && d.Type()&fs.ModeSymlink == 0 {
			if d.IsDir() {
				_ = os.Chmod(q, 0o700)
			} else {
				_ = os.Chmod(q, 0o600) // Windows will not delete a read-only file
			}
		}
		return nil
	})
	_ = os.RemoveAll(p)
	_ = os.Remove(p + ".manifest")
}
