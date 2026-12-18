package runs

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

// KeepFree is the disk a download never eats into: the machine's owner and its other programs need it more.
const KeepFree = 5 << 30

// fetchPatience is how long, in waits between tries, one file is tried before the run fails. Links last
// 12 hours (Wedge's signer), so an outage of hours is waited out (a laptop on a train, a router
// restarting); a link storage refuses, an expired one included, is not tried again.
const fetchPatience = 6 * time.Hour

// fetchWaitMax is the longest wait between two tries.
const fetchWaitMax = 2 * time.Minute

// errLinkRefused is storage saying no (an expired or wrong link, a missing object): trying again won't help.
var errLinkRefused = errors.New("storage refused the link")

// errBadHash is a file whose content is not what the order said: deleted, never used.
var errBadHash = errors.New("the file's SHA-256 is not the one in the order")

// errLowDisk is a download that would leave less than KeepFree.
var errLowDisk = errors.New("too little disk left")

// fetcher downloads files by link and checks each by hash. A checked file is kept with a marker beside
// it naming its hash, so a restarted run does not download it again.
type fetcher struct {
	HTTP  *http.Client
	Free  func(dir string) *uint64
	Sleep func(ctx context.Context, d time.Duration) error
}

// fetch puts link's content at dest if its SHA-256 is want. A file already there with that hash's
// marker is kept as is.
func (f *fetcher) fetch(ctx context.Context, link, want, dest string) error {
	if ok, _ := hasMarker(dest, want); ok {
		return nil
	}
	_ = os.Remove(dest + ".sha256") // a marker for another hash, or none: the file is fetched again
	var err error
	wait, waited := 2*time.Second, time.Duration(0)
	for {
		err = f.once(ctx, link, want, dest)
		if err == nil || errors.Is(err, errLinkRefused) || errors.Is(err, errBadHash) ||
			errors.Is(err, errLowDisk) || ctx.Err() != nil || waited >= fetchPatience {
			return err
		}
		if e := f.Sleep(ctx, wait); e != nil {
			return e
		}
		waited += wait
		wait = min(wait*2, fetchWaitMax)
	}
}

func (f *fetcher) once(ctx context.Context, link, want, dest string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, link, nil)
	if err != nil {
		return err
	}
	res, err := f.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	switch {
	case res.StatusCode == http.StatusOK:
	case res.StatusCode >= 500 || res.StatusCode == http.StatusTooManyRequests:
		return fmt.Errorf("storage answered %d", res.StatusCode)
	default:
		return fmt.Errorf("%w (%d)", errLinkRefused, res.StatusCode)
	}
	dir := filepath.Dir(dest)
	if res.ContentLength > 0 && !f.room(dir, uint64(res.ContentLength)) {
		return errLowDisk
	}
	part := dest + ".part"
	out, err := os.OpenFile(part, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	h := sha256.New()
	_, err = io.Copy(io.MultiWriter(out, h, &roomCheck{f: f, dir: dir}), res.Body)
	if cerr := out.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(part)
		return err
	}
	if hex.EncodeToString(h.Sum(nil)) != want {
		os.Remove(part)
		return errBadHash
	}
	if err := os.Rename(part, dest); err != nil {
		os.Remove(part)
		return err
	}
	return os.WriteFile(dest+".sha256", []byte(want), 0o600)
}

// room says whether need more bytes still leave KeepFree. A disk that cannot be read is not a reason to
// stop: the trainer's own errors still hold.
func (f *fetcher) room(dir string, need uint64) bool {
	if f.Free == nil {
		return true
	}
	free := f.Free(dir)
	return free == nil || *free >= need+KeepFree
}

// roomCheck looks at the disk every 256 MiB written, for downloads whose length was not given.
type roomCheck struct {
	f       *fetcher
	dir     string
	written uint64
}

func (r *roomCheck) Write(p []byte) (int, error) {
	before := r.written
	r.written += uint64(len(p))
	if r.written>>28 != before>>28 && !r.f.room(r.dir, 0) {
		return 0, errLowDisk
	}
	return len(p), nil
}

func hasMarker(dest, want string) (bool, error) {
	b, err := os.ReadFile(dest + ".sha256")
	if err != nil {
		return false, err
	}
	if string(b) != want {
		return false, nil
	}
	_, err = os.Stat(dest)
	return err == nil, nil
}
