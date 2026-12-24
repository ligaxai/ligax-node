package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/ligaxai/ligax-node/internal/host"
	"github.com/ligaxai/ligax-node/internal/release"
	"github.com/ligaxai/ligax-node/internal/runs"
	"github.com/ligaxai/ligax-node/internal/state"
	"github.com/ligaxai/ligax-node/internal/update"
	"github.com/ligaxai/ligax-node/protocol"
)

// Set by release builds (docs/release-list.md): -X main.releaseKeys=<base64url>,<base64url>
// -X main.releaseAddress=https://… -X main.packRegistry=<registry>/<path>. A build without release keys uses
// no list: its packs and storage come from `join --packs` and `--storage` (the lane's own test machines).
var (
	releaseKeys    = ""
	releaseAddress = ""
	packRegistry   = ""
	// poolRegistry is where pool packs are pulled from (-X main.poolRegistry=<registry>/<path>;
	// docs/release-list.md, "The pool list"). Empty: the program never asks for a pool list. Wedge answers it
	// only to machines LigaX owns, so one build may carry it for every machine: the server is the boundary.
	poolRegistry = ""
	// relayHosts are the chat relays' host names, comma-separated (-X main.relayHosts=…). The program
	// connects to no other relay, whatever Wedge names: someone who takes over Wedge cannot point a
	// machine's chats elsewhere (M5-D5). A build without them opens no relay socket.
	relayHosts = ""
)

// testRelayHosts adds relays for a build without release keys (the lane's own test machines),
// as `join --packs` and `--storage` stand in for the list. A release build never reads it.
const testRelayHosts = "LIGAX_TEST_RELAY_HOSTS"

// relayList is the relay hosts this build may connect to.
func relayList() []string {
	hosts := strings.Split(relayHosts, ",")
	if !usesReleaseList() {
		hosts = append(hosts, strings.Split(os.Getenv(testRelayHosts), ",")...)
	}
	return hosts
}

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

// registryPath is a registry and path images are pulled from: a host, then one or more path segments.
var registryPath = regexp.MustCompile(`^[a-z0-9]([a-z0-9.-]*[a-z0-9])?(:[0-9]{1,5})?(/[a-z0-9]([a-z0-9._-]*[a-z0-9])?)+$`)

// poolChannel is the pool list and the pool registry's tokens (docs/release-list.md, "The pool list"); nil
// when the build carries no pool registry.
type poolChannel struct {
	list *release.Pool
	cred func(ctx context.Context) (runs.RegistryCredential, error)
}

// newPool is the pool channel for a release build with a pool registry built in, nil otherwise. It refuses a
// pool registry that is no registry path: such a build could never pull a pool pack.
func newPool(h *release.Holder, token func(context.Context) (string, error),
	registryToken func(ctx context.Context, token string) (*protocol.PoolRegistryToken, error)) (*poolChannel, error) {
	if h == nil || poolRegistry == "" {
		return nil, nil
	}
	if !registryPath.MatchString(poolRegistry) || poolRegistry == packRegistry {
		return nil, fmt.Errorf("this build's pool registry %q is not a registry path of its own", poolRegistry)
	}
	return &poolChannel{
		list: &release.Pool{Keys: h.Keys, Address: h.Address, Token: token},
		cred: func(ctx context.Context) (runs.RegistryCredential, error) {
			t, err := token(ctx)
			if err != nil {
				return runs.RegistryCredential{}, err
			}
			a, err := registryToken(ctx, t)
			if err != nil {
				return runs.RegistryCredential{}, err
			}
			return runs.RegistryCredential{Registry: a.Registry, Username: a.Username, Token: a.Token}, nil
		},
	}, nil
}

// refOf is how internal/runs names a pack: a pool pack's image under the pool registry, any other under the
// pack registry. "" for an image pack whose registry this build does not carry.
func refOf(p release.Pack) string {
	reg := packRegistry
	if p.Pool {
		reg = poolRegistry
	}
	if p.Image != "" && reg == "" {
		return ""
	}
	return p.Ref(reg)
}

// packsFrom turns a list into this machine's pack per engine: its own system's builds, the highest spec it
// speaks, the build for its hardware. A Linux image pack needs the registry built in; without one it is
// left out (its work is then refused no_engine). The pool list's packs (pool, nil with none) join the list's
// in that choice, but never for an engine the list names. poolKnown false: the machine has not heard yet
// whether it has a pool list, so the pool images it holds are kept.
func packsFrom(main *release.List, pool *release.PoolList, poolKnown, nvidia bool,
	log *slog.Logger) (map[string]string, []string, []protocol.PackChoice) {
	return packsFor(runtime.GOOS+"-"+runtime.GOARCH, main, pool, poolKnown, nvidia, log)
}

// packsFor is packsFrom for a given GOOS-GOARCH, so a test on one system can check another's.
func packsFor(target string, main *release.List, pool *release.PoolList, poolKnown, nvidia bool,
	log *slog.Logger) (map[string]string, []string, []protocol.PackChoice) {
	extra, refused := release.PoolPacks(main, pool)
	for _, engine := range refused {
		log.Warn("pool list: an engine the release list names is refused", "engine", engine)
	}
	merged := *main
	merged.Packs = append(append([]release.Pack(nil), main.Packs...), extra...)
	l := &merged
	// Kept: every pack the list names for this system, every build and every spec, so an older program this
	// machine goes back to still finds its own (docs/release-list.md, "Packs a machine no longer needs").
	seen := map[int]bool{}
	var every []int
	for _, p := range l.Packs {
		if !seen[p.Spec] {
			seen[p.Spec] = true
			every = append(every, p.Spec)
		}
	}
	var keep []string
	for _, p := range l.PacksFor(target, every...) {
		if ref := refOf(p); ref != "" {
			keep = append(keep, ref)
		}
	}
	if !poolKnown && poolRegistry != "" {
		keep = append(keep, runs.KeepUnder(poolRegistry))
	}
	out := map[string]string{}
	var chosen []protocol.PackChoice
	for engine, p := range release.Choose(l.PacksFor(target, specs...), nvidia) {
		ref := refOf(p)
		if ref == "" {
			log.Warn("release list: an image pack, but this build has no registry", "engine", engine)
			continue
		}
		out[engine] = ref
		chosen = append(chosen, protocol.PackChoice{Engine: p.Engine, Version: p.Version, Target: p.Target})
	}
	// In engine order: the heartbeat says the same thing the same way each time.
	sort.Slice(chosen, func(i, j int) bool { return chosen[i].Engine < chosen[j].Engine })
	return out, keep, chosen
}

// wireRelease connects the holder to the run manager: every list taken (the held one at start too) sets
// the packs and storage, and removes packs no longer named, except those a build being updated from ran
// (upd.KeepPacks). Native packs the machine lacks are fetched from the release address, checked by size
// and hash. It returns the packs chosen, for the heartbeat.
func wireRelease(ctx context.Context, h *release.Holder, pool *poolChannel, mgr *runs.Manager,
	upd *update.Updater, log *slog.Logger) *choice {
	nvidia := len(host.GPUs(ctx)) > 0
	chosen := &choice{}
	h.Took = func(l *release.List) {
		var pl *release.PoolList
		known := true
		if pool != nil {
			pl, known = pool.list.List()
		}
		packs, keep, picked := packsFrom(l, pl, known, nvidia, log)
		chosen.set(picked)
		keep = append(keep, upd.KeepPacks()...)
		mgr.SetRelease(packs, l.Storage)
		log.Info("release list taken", "serial", l.Serial, "current", l.Current(), "packs", len(packs))
		// Pruned out of the way of the caller: removing a pack can take a while.
		go func() {
			if gone := mgr.Prune(ctx, keep); len(gone) > 0 {
				log.Info("packs no longer in the release list removed", "removed", gone)
			}
		}()
	}
	switch l := mgr.Launcher.(type) {
	case *runs.Native:
		l.Download = h.Download
	case runs.Docker:
		l.Registry = packRegistry
		// Before any pull: a pool pull cut short by a previous run's crash leaves its token folder behind.
		if n, err := runs.SweepPoolConfigs(mgr.Dir); err != nil {
			log.Warn("old pool pull folders not removed", "error", err.Error())
		} else if n > 0 {
			log.Info("old pool pull folders removed", "count", n)
		}
		if pool != nil {
			l.PoolRegistry, l.PoolCredential, l.StateDir = poolRegistry, pool.cred, mgr.Dir
		}
		mgr.Launcher = l
	}
	mgr.Standing = h.Standing
	return chosen
}

// choice is the packs the last list taken gives this machine, read by the heartbeat while a list is taken.
type choice struct {
	mu    sync.Mutex
	packs []protocol.PackChoice
}

func (c *choice) set(p []protocol.PackChoice) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.packs = p
}

// Load is the heartbeat's `packs`.
func (c *choice) Load() []protocol.PackChoice {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]protocol.PackChoice(nil), c.packs...)
}

// releaseLoop fetches the list at start, every release.Every, and sooner when Wedge names a higher serial;
// the pool list with it, each time, whether or not the release list changed.
func releaseLoop(ctx context.Context, h *release.Holder, pool *poolChannel, hints <-chan int64, log *slog.Logger) {
	var hint int64
	for {
		if h.Due(hint) {
			if err := h.Refresh(ctx); err != nil && ctx.Err() == nil {
				log.Warn("release list not taken", "error", err.Error())
			}
			if pool != nil {
				refreshPool(ctx, h, pool, log)
			}
			hint = 0
		} else if pool != nil && pool.list.DropExpired() {
			// The held pool list expired between fetches: its packs drop out now and their images are pruned.
			log.Info("pool list expired")
			if l := h.List(); l != nil && h.Took != nil {
				h.Took(l)
			}
		}
		select {
		case <-ctx.Done():
			return
		case hint = <-hints:
		case <-time.After(time.Minute):
		}
	}
}

// refreshPool fetches the pool list and, when the packs it gives changed, sets the packs again from the
// release list held (and prunes). A 404 is no pool list: quiet, as it is for every customer's machine.
func refreshPool(ctx context.Context, h *release.Holder, pool *poolChannel, log *slog.Logger) {
	changed, err := pool.list.Refresh(ctx)
	if err != nil && ctx.Err() == nil {
		log.Warn("pool list not taken", "error", err.Error())
	}
	if !changed {
		return
	}
	if pl, _ := pool.list.List(); pl != nil {
		log.Info("pool list taken", "serial", pl.Serial, "packs", len(pl.Packs))
	}
	// Outside the holder's lock: Took is the holder's callback, and List takes that lock.
	if l := h.List(); l != nil && h.Took != nil {
		h.Took(l)
	}
}

// releaseFixes is what `ligax-node check` tells a person for each release problem.
var releaseFixes = map[string]string{
	"update_needed":           "This version of ligax-node is no longer supported. Update it from the LigaX screen.",
	"release_list_stale":      "This machine has not had LigaX's release list for a long time. Check it can reach the internet, or install ligax-node again from the LigaX screen.",
	"release_list_expired":    "LigaX's release list on this machine has expired. Work goes on; check it can reach the internet.",
	"no_release_list":         "This machine holds no release list LigaX signed, so it takes no work. Check it can reach the internet.",
	"release_list_unwritable": "The release list could not be saved in ligax-node's folder: check the disk has room.",
	"serial_missing":          "A file ligax-node keeps was removed. Work goes on; if this stays, install ligax-node again.",
	"unknown_key":             "The release list is signed with a key this version does not know. Update ligax-node from the LigaX screen.",
	"bad_signature":           "The release list this machine fetched did not check out, and was not used.",
	"bad_list":                "The release list this machine fetched did not check out, and was not used.",
	"unknown_format":          "The release list is newer than this version reads. Update ligax-node from the LigaX screen.",
	"not_yet_valid":           "The release list is dated in the future: check this machine's clock (NTP).",
	"old_serial":              "The release list offered was older than the one this machine has, and was not used.",
	"release_list_unreadable": "The release list this machine keeps cannot be read, and was not used. It is fetched again.",
}

// heldNoneFixes replaces releaseFixes for a refusal reason when the machine holds no list: the codes are the
// same, but "the list on this machine" and "older than the one it has" would then be untrue.
var heldNoneFixes = map[string]string{
	"release_list_expired": "The release list at LigaX's address has expired, so it was not taken; the machine waits for a fresh one.",
	"old_serial":           "The release list offered was older than one this machine took before, and was not used.",
}

// releaseCheck is what `ligax-node check` prints for the release list, one line each: where the machine
// stands, and why the last list fetched was refused (saved by the service, release.ReasonFile). None when
// all is well or the build uses no list.
func releaseCheck(dir string) []string {
	h, err := newHolder(dir)
	if err != nil {
		return []string{err.Error()}
	}
	if h == nil {
		return nil
	}
	// Before join a machine holds no list, and that is no problem yet.
	if _, err := (&state.Store{Dir: dir}).Machine(); err != nil {
		return nil
	}
	_ = h.Open()
	var out []string
	problem := h.Problem()
	for i, code := range []string{problem, h.Reason()} {
		if code == "" || (len(out) > 0 && strings.HasSuffix(out[0], "("+code+")")) {
			continue
		}
		if fix, ok := heldNoneFixes[code]; ok && i == 1 && problem == "no_release_list" {
			out = append(out, fmt.Sprintf("%s (%s)", fix, code))
		} else if fix, ok := releaseFixes[code]; ok {
			out = append(out, fmt.Sprintf("%s (%s)", fix, code))
		} else {
			out = append(out, code)
		}
	}
	return out
}
