// Command ligax-release makes what a release publishes (docs/release-list.md): the program's archives, the
// release list, and its signature file from a signature the release key made elsewhere.
//
// It never holds the release key. The key stays in a KMS that only the release signer may use; release/publish.sh
// asks the KMS to sign the bytes `msg` writes, and hands the 64-byte answer to `sig`. Every list is read back
// through internal/release, the same code a machine runs, before it is published: a list this program would
// refuse never leaves the folder.
//
//	ligax-release pack   -version 1.4.0 -target linux-amd64 -bin ./ligax-node -out DIR
//	ligax-release list   -dir DIR -serial N -storage host/bucket,… [-packs packs.json] [-days 30] > release-list.json
//	ligax-release pool   -serial N -packs pool-packs.json [-days 30] > pool-list.json
//	ligax-release msg    [-pool] -list release-list.json > msg.bin
//	ligax-release sig    [-pool] -list release-list.json -key <base64url>[,<base64url>] -raw sig.bin[,sig2.bin] > release-list.json.sig
//	ligax-release verify [-pool] -list release-list.json -sig release-list.json.sig -keys <base64url>,…
//
// -pool reads the file as the pool list (docs/release-list.md, "The pool list"): the same keys sign it, over a
// domain of its own, so the flag must match the file or the signature never checks out.
package main

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/protocol"
)

func main() {
	if len(os.Args) < 2 {
		fail(errors.New("usage: ligax-release pack|list|pool|msg|sig|verify …"))
	}
	var err error
	switch os.Args[1] {
	case "pack":
		err = pack(os.Args[2:])
	case "list":
		err = list(os.Args[2:], os.Stdout, time.Now())
	case "pool":
		err = pool(os.Args[2:], os.Stdout, time.Now())
	case "msg":
		err = msg(os.Args[2:], os.Stdout)
	case "sig":
		err = sig(os.Args[2:], os.Stdout)
	case "verify":
		err = verify(os.Args[2:], time.Now())
	default:
		err = fmt.Errorf("unknown command %q", os.Args[1])
	}
	if err != nil {
		fail(err)
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "ligax-release:", err)
	os.Exit(1)
}

// message is the exact bytes the release key signs for a file: the release list's or the pool list's domain
// (internal/release), then the file's bytes. Taken from internal/release, never written here a second time.
func message(b []byte, isPool bool) []byte {
	if isPool {
		return release.PoolMessage(b)
	}
	return release.Message(b)
}

var (
	versionRE = regexp.MustCompile(`^(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})$`)
	targetRE  = regexp.MustCompile(`^(linux|darwin|windows)-(amd64|arm64)$`)
	programRE = regexp.MustCompile(`^ligax-node-((?:0|[1-9][0-9]{0,5})\.(?:0|[1-9][0-9]{0,5})\.(?:0|[1-9][0-9]{0,5}))-((?:linux|darwin|windows)-(?:amd64|arm64))\.(tar\.gz|zip)$`)
)

// epoch is every archive member's time: the same binary always makes the same archive, so its hash says
// which build it is and nothing about when it was packed.
var epoch = time.Date(2000, 1, 1, 0, 0, 0, 0, time.UTC)

// pack makes ligax-node-<version>-<target>.tar.gz (.zip for Windows) holding the one program file,
// ligax-node (ligax-node.exe), mode 0755, at the top: what the install scripts and the update unpack.
func pack(args []string) error {
	fs := flag.NewFlagSet("pack", flag.ContinueOnError)
	ver := fs.String("version", "", "the program's version, x.y.z")
	target := fs.String("target", "", "GOOS-GOARCH")
	bin := fs.String("bin", "", "the built program")
	out := fs.String("out", "", "the folder to write the archive into")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if !versionRE.MatchString(*ver) || !targetRE.MatchString(*target) || *bin == "" || *out == "" {
		return errors.New("pack needs -version x.y.z, -target GOOS-GOARCH, -bin and -out")
	}
	body, err := os.ReadFile(*bin)
	if err != nil {
		return err
	}
	windows := strings.HasPrefix(*target, "windows-")
	name, member := "ligax-node-"+*ver+"-"+*target+".tar.gz", "ligax-node"
	if windows {
		name, member = strings.TrimSuffix(name, ".tar.gz")+".zip", "ligax-node.exe"
	}
	var buf bytes.Buffer
	if windows {
		zw := zip.NewWriter(&buf)
		h := &zip.FileHeader{Name: member, Method: zip.Deflate, Modified: epoch}
		h.SetMode(0o755)
		w, err := zw.CreateHeader(h)
		if err != nil {
			return err
		}
		if _, err := w.Write(body); err != nil {
			return err
		}
		if err := zw.Close(); err != nil {
			return err
		}
	} else {
		gz, _ := gzip.NewWriterLevel(&buf, gzip.BestCompression) // no name, no time: reproducible
		tw := tar.NewWriter(gz)
		if err := tw.WriteHeader(&tar.Header{Name: member, Mode: 0o755, Size: int64(len(body)),
			ModTime: epoch, Typeflag: tar.TypeReg, Format: tar.FormatPAX}); err != nil {
			return err
		}
		if _, err := tw.Write(body); err != nil {
			return err
		}
		if err := tw.Close(); err != nil {
			return err
		}
		if err := gz.Close(); err != nil {
			return err
		}
	}
	return os.WriteFile(filepath.Join(*out, name), buf.Bytes(), 0o644)
}

// packEntry is one line of packs.json: a pack as the list carries it, without the hash and size of a native
// archive, which list works out from the file in -dir itself (it never takes a hash on trust).
type packEntry struct {
	Engine  string `json:"engine"`
	Version string `json:"version"`
	Target  string `json:"target"`
	Spec    int    `json:"spec"`
	Archive string `json:"archive,omitempty"`
	Image   string `json:"image,omitempty"`
}

// wireList is the list as published, field for field docs/release-list.md's order.
type wireList struct {
	Format    int               `json:"format"`
	Serial    int64             `json:"serial"`
	IssuedAt  string            `json:"issued_at"`
	ExpiresAt string            `json:"expires_at"`
	Programs  []release.Program `json:"programs"`
	Supported []string          `json:"supported"`
	Packs     []json.RawMessage `json:"packs"`
	Storage   []protocol.Bucket `json:"storage"`
}

// list builds release-list.json from the program archives in -dir (every one, newest three versions at most),
// the packs named in -packs (native archives hashed from -dir) and the storage buckets.
func list(args []string, w io.Writer, now time.Time) error {
	fs := flag.NewFlagSet("list", flag.ContinueOnError)
	dir := fs.String("dir", "", "the folder holding the archives")
	serial := fs.Int64("serial", 0, "the list's serial: above every list published before")
	storage := fs.String("storage", "", "host/bucket,… order links may point into")
	packsFile := fs.String("packs", "", "packs.json: the packs this list names")
	days := fs.Int("days", 30, "days until the list expires, at most 45")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *dir == "" || *serial <= 0 || *days < 1 || time.Duration(*days)*24*time.Hour > release.MaxLife {
		return errors.New("list needs -dir, a -serial above 0 and -days between 1 and 45")
	}
	l := wireList{Format: release.Format, Serial: *serial, Programs: []release.Program{}, Packs: []json.RawMessage{},
		Storage: []protocol.Bucket{}}
	at := now.UTC().Truncate(time.Second)
	l.IssuedAt, l.ExpiresAt = at.Format(time.RFC3339), at.Add(time.Duration(*days)*24*time.Hour).Format(time.RFC3339)

	entries, err := os.ReadDir(*dir)
	if err != nil {
		return err
	}
	versions := map[string]bool{}
	for _, e := range entries {
		m := programRE.FindStringSubmatch(e.Name())
		if m == nil {
			continue
		}
		if (m[3] == "zip") != strings.HasPrefix(m[2], "windows-") {
			return fmt.Errorf("%s: Windows builds are .zip, the others .tar.gz", e.Name())
		}
		sum, size, err := hashFile(filepath.Join(*dir, e.Name()))
		if err != nil {
			return err
		}
		l.Programs = append(l.Programs, release.Program{Version: m[1], Target: m[2], Archive: e.Name(), SHA256: sum, Size: size})
		versions[m[1]] = true
	}
	for v := range versions {
		l.Supported = append(l.Supported, v)
	}
	sort.Slice(l.Supported, func(i, j int) bool { return release.Compare(l.Supported[i], l.Supported[j]) > 0 })
	if len(l.Supported) > 3 {
		return fmt.Errorf("%d program versions in %s: a list supports three at most (R6.3); remove the oldest", len(l.Supported), *dir)
	}
	sort.Slice(l.Programs, func(i, j int) bool { return l.Programs[i].Archive < l.Programs[j].Archive })

	if *packsFile != "" {
		raw, err := os.ReadFile(*packsFile)
		if err != nil {
			return err
		}
		var packs []packEntry
		dec := json.NewDecoder(bytes.NewReader(raw))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&packs); err != nil {
			return fmt.Errorf("%s: %w", *packsFile, err)
		}
		for _, p := range packs {
			var item any
			if p.Image != "" {
				item = p
			} else {
				sum, size, err := hashFile(filepath.Join(*dir, filepath.Base(p.Archive)))
				if err != nil {
					return err
				}
				item = release.Pack{Engine: p.Engine, Version: p.Version, Target: p.Target, Spec: p.Spec,
					Archive: p.Archive, SHA256: sum, Size: size}
			}
			b, _ := json.Marshal(item)
			l.Packs = append(l.Packs, b)
		}
	}
	for _, item := range strings.Split(*storage, ",") {
		if item = strings.TrimSpace(item); item == "" {
			continue
		}
		h, b, ok := strings.Cut(item, "/")
		if !ok {
			return fmt.Errorf("storage %q is not host/bucket", item)
		}
		l.Storage = append(l.Storage, protocol.Bucket{Host: h, Name: b})
	}
	out, err := json.MarshalIndent(l, "", "  ")
	if err != nil {
		return err
	}
	out = append(out, '\n')
	// Read back by the machine's own parser, signatures aside: what it would refuse is never written.
	if _, err := release.Parse(out); err != nil {
		return err
	}
	_, err = w.Write(out)
	return err
}

// poolEntry is one line of pool-packs.json: an image pack, by manifest digest. Pool packs are images only.
type poolEntry struct {
	Engine  string `json:"engine"`
	Version string `json:"version"`
	Target  string `json:"target"`
	Spec    int    `json:"spec"`
	Image   string `json:"image"`
}

// wirePool is the pool list as published, field for field docs/release-list.md's order.
type wirePool struct {
	Format    int         `json:"format"`
	Kind      string      `json:"kind"`
	Serial    int64       `json:"serial"`
	IssuedAt  string      `json:"issued_at"`
	ExpiresAt string      `json:"expires_at"`
	Packs     []poolEntry `json:"packs"`
}

// pool builds pool-list.json from the image packs in -packs. The serial must be above every pool list
// published before: a machine refuses one below the last it took.
func pool(args []string, w io.Writer, now time.Time) error {
	fs := flag.NewFlagSet("pool", flag.ContinueOnError)
	serial := fs.Int64("serial", 0, "the pool list's serial: above every pool list published before")
	packsFile := fs.String("packs", "", "pool-packs.json: the image packs this pool list names")
	days := fs.Int("days", 30, "days until the list expires, at most 45")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *packsFile == "" || *serial <= 0 || *days < 1 || time.Duration(*days)*24*time.Hour > release.MaxLife {
		return errors.New("pool needs -packs, a -serial above 0 and -days between 1 and 45")
	}
	raw, err := os.ReadFile(*packsFile)
	if err != nil {
		return err
	}
	l := wirePool{Format: release.Format, Kind: release.PoolKind, Serial: *serial}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&l.Packs); err != nil {
		return fmt.Errorf("%s: %w", *packsFile, err)
	}
	at := now.UTC().Truncate(time.Second)
	l.IssuedAt, l.ExpiresAt = at.Format(time.RFC3339), at.Add(time.Duration(*days)*24*time.Hour).Format(time.RFC3339)
	out, err := json.MarshalIndent(l, "", "  ")
	if err != nil {
		return err
	}
	out = append(out, '\n')
	// Read back by the machine's own parser, signatures aside: what it would refuse is never written.
	if _, err := release.ParsePool(out); err != nil {
		return err
	}
	_, err = w.Write(out)
	return err
}

func hashFile(path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

// msg writes the exact bytes the release key signs: the domain, then the list's bytes.
func msg(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("msg", flag.ContinueOnError)
	path := fs.String("list", "", "release-list.json")
	isPool := fs.Bool("pool", false, "the file is the pool list")
	if err := fs.Parse(args); err != nil {
		return err
	}
	b, err := os.ReadFile(*path)
	if err != nil {
		return err
	}
	_, err = w.Write(message(b, *isPool))
	return err
}

// sig wraps raw 64-byte signatures into release-list.json.sig, naming each signature's key by its id. One
// signature, or two during a key rotation (docs/release-list.md, "Rotation"): each must check out against
// the list and one of the keys given, and no key may sign twice. The keys are the public halves machines
// carry, so publish.sh can pass LIGAX_RELEASE_KEYS whole and the tool finds which key made each signature.
func sig(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("sig", flag.ContinueOnError)
	keyText := fs.String("key", "", "the release keys' public halves, base64url, comma-separated")
	path := fs.String("list", "", "release-list.json")
	rawPaths := fs.String("raw", "", "the 64-byte signatures the KMS made over `msg`'s bytes, comma-separated")
	isPool := fs.Bool("pool", false, "the file is the pool list")
	if err := fs.Parse(args); err != nil {
		return err
	}
	keys, err := release.ParseKeys(*keyText)
	if err != nil {
		return err
	}
	b, err := os.ReadFile(*path)
	if err != nil {
		return err
	}
	msg := message(b, *isPool)
	var sigs []map[string]string
	used := map[string]bool{}
	for _, rp := range strings.Split(*rawPaths, ",") {
		if rp = strings.TrimSpace(rp); rp == "" {
			continue
		}
		raw, err := os.ReadFile(rp)
		if err != nil {
			return err
		}
		id := ""
		for _, k := range keys {
			if len(raw) == ed25519.SignatureSize && ed25519.Verify(k, msg, raw) {
				id = release.KeyID(k)
			}
		}
		switch {
		case id == "":
			return fmt.Errorf("the signature in %s does not match this list and any key given", rp)
		case used[id]:
			// Two KMS versions of one key, or one version named twice: a rotation needs two keys.
			return fmt.Errorf("two signatures by key %s: a rotation signs with two different keys", id)
		}
		used[id] = true
		sigs = append(sigs, map[string]string{"key_id": id, "sig": protocol.B64.EncodeToString(raw)})
	}
	if len(sigs) == 0 || len(sigs) > release.MaxKeys {
		return fmt.Errorf("one or %d signatures", release.MaxKeys)
	}
	out, _ := json.Marshal(map[string]any{"format": release.Format, "sigs": sigs})
	_, err = w.Write(out)
	return err
}

// verify checks a list and its signature file exactly as a machine takes a new one.
func verify(args []string, now time.Time) error {
	fs := flag.NewFlagSet("verify", flag.ContinueOnError)
	path := fs.String("list", "", "release-list.json")
	sigPath := fs.String("sig", "", "release-list.json.sig")
	keys := fs.String("keys", "", "the public keys a build carries, base64url, comma-separated")
	isPool := fs.Bool("pool", false, "the file is the pool list")
	if err := fs.Parse(args); err != nil {
		return err
	}
	pubs, err := release.ParseKeys(*keys)
	if err != nil {
		return err
	}
	b, err := os.ReadFile(*path)
	if err != nil {
		return err
	}
	s, err := os.ReadFile(*sigPath)
	if err != nil {
		return err
	}
	if *isPool {
		l, err := release.VerifyPool(b, s, pubs, now)
		if err != nil {
			return err
		}
		fmt.Printf("pool list %d: %d packs, expires %s\n", l.Serial, len(l.Packs), l.ExpiresAt.Format(time.RFC3339))
		return nil
	}
	l, err := release.Verify(b, s, pubs, now)
	if err != nil {
		return err
	}
	fmt.Printf("release list %d: current %s, %d program builds, %d packs, %d buckets, expires %s\n",
		l.Serial, l.Current(), len(l.Programs), len(l.Packs), len(l.Storage), l.ExpiresAt.Format(time.RFC3339))
	return nil
}
