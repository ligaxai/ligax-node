package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"runtime"
	"time"

	"github.com/ligaxai/ligax-node/internal/host"
	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/internal/runs"
)

// Set by release builds (docs/release-list.md): -X main.releaseKeys=<base64url>,<base64url>
// -X main.releaseAddress=https://… -X main.packRegistry=<registry>/<path>. A build without release keys uses
// no list: its packs and storage come from `join --packs` and `--storage` (the lane's own test machines).
var (
	releaseKeys    = ""
	releaseAddress = ""
	packRegistry   = ""
)

// specs are the engine SPEC versions this program speaks (engine/SPEC.md).
var specs = []int{1}

// usesReleaseList says whether this build takes its packs and storage from the signed list.
func usesReleaseList() bool { return releaseKeys != "" }

// newHolder is the release list holder for a release build, nil for one without keys. It refuses a build
// that has keys but no address: such a machine could never take a list, and would never take work.
func newHolder(dir string) (*release.Holder, error) {
	if !usesReleaseList() {
		return nil, nil
	}
	keys, err := release.ParseKeys(releaseKeys)
	if err != nil {
		return nil, err
	}
	if releaseAddress == "" {
		return nil, errors.New("this build carries release keys but no release address")
	}
	return &release.Holder{Dir: dir, Keys: keys, Version: version, Address: releaseAddress}, nil
}

// packsFrom turns a list into this machine's pack per engine: its own system's builds, the highest spec it
// speaks, the build for its hardware. A Linux image pack needs the registry built in; without one it is
// left out (its work is then refused no_engine).
func packsFrom(l *release.List, nvidia bool, log *slog.Logger) (map[string]string, []string) {
	target := runtime.GOOS + "-" + runtime.GOARCH
	all := l.PacksFor(target, specs...)
	var keep []string
	for _, p := range all {
		if p.Image != "" && packRegistry == "" {
			continue
		}
		keep = append(keep, p.Ref(packRegistry))
	}
	out := map[string]string{}
	for engine, p := range release.Choose(all, nvidia) {
		if p.Image != "" && packRegistry == "" {
			log.Warn("release list: an image pack, but this build has no registry", "engine", engine)
			continue
		}
		out[engine] = p.Ref(packRegistry)
	}
	return out, keep
}

// wireRelease connects the holder to the run manager: every list taken (the held one at start too) sets
// the packs and storage, and removes packs no longer named. Native packs the machine lacks are fetched
// from the release address, checked by size and hash.
func wireRelease(ctx context.Context, h *release.Holder, mgr *runs.Manager, log *slog.Logger) {
	nvidia := len(host.GPUs(ctx)) > 0
	h.Took = func(l *release.List) {
		packs, keep := packsFrom(l, nvidia, log)
		mgr.SetRelease(packs, l.Storage)
		log.Info("release list taken", "serial", l.Serial, "current", l.Current(), "packs", len(packs))
		// Pruned out of the way of the caller: removing a pack can take a while.
		go func() {
			if gone := mgr.Prune(ctx, keep); len(gone) > 0 {
				log.Info("packs no longer in the release list removed", "removed", gone)
			}
		}()
	}
	if n, ok := mgr.Launcher.(*runs.Native); ok {
		n.Download = h.Download
	}
	mgr.Standing = h.Standing
}

// releaseLoop fetches the list at start, every release.Every, and sooner when Wedge names a higher serial.
func releaseLoop(ctx context.Context, h *release.Holder, hints <-chan int64, log *slog.Logger) {
	var hint int64
	for {
		if h.Due(hint) {
			if err := h.Refresh(ctx); err != nil && ctx.Err() == nil {
				log.Warn("release list not taken", "error", err.Error())
			}
			hint = 0
		}
		select {
		case <-ctx.Done():
			return
		case hint = <-hints:
		case <-time.After(time.Minute):
		}
	}
}

// releaseFixes is what `ligax-node check` tells a person for each release problem.
var releaseFixes = map[string]string{
	"update_needed":           "This version of ligax-node is no longer supported. Update it from the LigaX screen.",
	"release_list_stale":      "This machine has not had LigaX's release list for a long time. Check it can reach the internet, or install ligax-node again from the LigaX screen.",
	"release_list_expired":    "LigaX's release list on this machine has expired. Work goes on; check it can reach the internet.",
	"no_release_list":         "This machine has not fetched LigaX's release list yet. Check it can reach the internet.",
	"serial_missing":          "A file ligax-node keeps was removed. Work goes on; if this stays, install ligax-node again.",
	"unknown_key":             "The release list is signed with a key this version does not know. Update ligax-node from the LigaX screen.",
	"bad_signature":           "The release list this machine fetched did not check out, and was not used.",
	"bad_list":                "The release list this machine fetched did not check out, and was not used.",
	"unknown_format":          "The release list is newer than this version reads. Update ligax-node from the LigaX screen.",
	"not_yet_valid":           "The release list is dated in the future: check this machine's clock (NTP).",
	"old_serial":              "The release list offered was older than the one this machine has, and was not used.",
	"release_list_unreadable": "The release list this machine keeps cannot be read. It is fetched again.",
}

// releaseCheck is the line `ligax-node check` prints for the held list, "" when all is well or the build
// uses no list.
func releaseCheck(dir string) string {
	h, err := newHolder(dir)
	if err != nil {
		return err.Error()
	}
	if h == nil {
		return ""
	}
	_ = h.Open()
	p := h.Problem()
	if p == "" {
		return ""
	}
	if fix, ok := releaseFixes[p]; ok {
		return fmt.Sprintf("%s (%s)", fix, p)
	}
	return p
}
