package runs

// The self-test (M4d, R1.4): what this machine can do, proved by doing it on the bases Wedge sent with
// `prepare` orders, never guessed from the GPU's name. Wedge places work on a machine only once its
// self-test has passed, and only bases as large as the largest it trained.
//
// It runs when what it proved may have changed: after a base arrives, when the program or a pack is not
// the one the stored result was proved with (after joining, after an update), and on a `recheck`. Never
// while a run is carried out, and a run is never started while it goes: one thing at a time.

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/ligaxai/ligax-node/engine"
	"github.com/ligaxai/ligax-node/protocol"
)

// agentMessageTokens is the message a server's self-test answers, as long as an agent's turn usually is.
const agentMessageTokens = 3000

// selftestTimeout bounds one pack's self-test: it trains a few steps and answers one question.
const selftestTimeout = 30 * time.Minute

// SelfTest is the machine's last self-test, as the heartbeat sends it (wedge-machines-v1 `self_test`).
type SelfTest struct {
	State       string   `json:"state"` // running, passed, failed
	At          string   `json:"at"`
	Proved      []string `json:"proved"`
	Reason      *string  `json:"reason"`
	Detail      *string  `json:"detail"`
	TrainUpToB  *float64 `json:"train_up_to_b"`
	RunUpToB    *float64 `json:"run_up_to_b"`
	FirstWordMS *int     `json:"first_word_ms"`
}

// heldBase is a base whose every file arrived and checked out.
type heldBase struct {
	RepoID   string  `json:"repo_id"`
	Revision string  `json:"revision"`
	ParamsB  float64 `json:"params_b"`
}

// savedTest is the stored result and what it was proved with.
type savedTest struct {
	Key    string   `json:"key"`
	Result SelfTest `json:"result"`
}

func (m *Manager) basesPath() string    { return filepath.Join(m.Dir, "bases", "held.json") }
func (m *Manager) selftestPath() string { return filepath.Join(m.Dir, "runs", "selftest.json") }

// Prepare takes a `prepare` order: it fetches the base, checks every file's hash, and then runs the
// self-test again. It returns a refusal code, or "" when it was taken; the heartbeat's `bases` says when
// the base has arrived, so a fetch that failed is simply sent again by Wedge.
func (m *Manager) Prepare(ctx context.Context, p protocol.Prepare) string {
	m.init()
	if m.Launcher == nil || len(m.Packs) == 0 {
		return CodeNoEngine
	}
	if m.Paused != nil && m.Paused() {
		return CodePaused
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cur != nil || m.chore != "" {
		return CodeBusy
	}
	m.chore = "prepare"
	m.wg.Add(1)
	go func() {
		defer m.wg.Done()
		ok := m.fetchBase(ctx, p.Base)
		m.mu.Lock()
		m.chore = ""
		m.mu.Unlock()
		if ok {
			m.Due(ctx)
		}
	}()
	return ""
}

func (m *Manager) fetchBase(ctx context.Context, b protocol.BaseFiles) bool {
	dir := m.baseDir(b.RepoID, b.Revision)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		m.Log.Error("base folder", "error", err.Error())
		return false
	}
	f := &fetcher{HTTP: m.HTTP, Free: m.Free, Sleep: m.Sleep}
	for _, file := range b.Files {
		if err := f.fetch(ctx, file.Link, file.SHA256, filepath.Join(dir, file.Name)); err != nil {
			m.Log.Warn("base not fetched", "repo", b.RepoID, "error", scrub(err))
			return false
		}
	}
	params, err := countParams(dir)
	if err != nil || params <= 0 {
		// A base whose size cannot be read proves nothing: the self-test would claim a size it guessed.
		m.Log.Warn("base not used: its size cannot be read", "repo", b.RepoID)
		return false
	}
	held := m.held()
	kept := held[:0]
	for _, h := range held {
		if h.RepoID != b.RepoID || h.Revision != b.Revision {
			kept = append(kept, h)
		}
	}
	kept = append(kept, heldBase{RepoID: b.RepoID, Revision: b.Revision, ParamsB: params})
	if err := writeJSON(m.basesPath(), kept); err != nil {
		m.Log.Error("bases list not written", "error", err.Error())
		return false
	}
	m.Log.Info("base ready", "repo", b.RepoID, "params_b", params)
	return true
}

// held lists the bases that arrived whole, whose folder is still there.
func (m *Manager) held() []heldBase {
	var list []heldBase
	if b, err := os.ReadFile(m.basesPath()); err == nil && json.Unmarshal(b, &list) == nil {
		out := list[:0]
		for _, h := range list {
			if _, err := os.Stat(m.baseDir(h.RepoID, h.Revision)); err == nil {
				out = append(out, h)
			}
		}
		return out
	}
	return nil
}

// Bases is the heartbeat's `bases`: what this machine holds, so Wedge sends no base twice.
func (m *Manager) Bases() json.RawMessage {
	m.init()
	list := m.held()
	if list == nil {
		list = []heldBase{}
	}
	b, _ := json.Marshal(list)
	return b
}

// SelfTestReport is the heartbeat's `self_test`: running while it goes, else the stored result for what
// the machine has now. A result proved with another program, pack or base set is not sent: it would
// claim what the machine as it is now has not shown.
func (m *Manager) SelfTestReport() json.RawMessage {
	m.init()
	m.mu.Lock()
	chore := m.chore
	m.mu.Unlock()
	if chore == "selftest" {
		b, _ := json.Marshal(SelfTest{State: "running", At: time.Now().UTC().Format(time.RFC3339), Proved: []string{}})
		return b
	}
	if s, ok := m.saved(); ok && s.Key == m.testKey() {
		b, _ := json.Marshal(s.Result)
		return b
	}
	return json.RawMessage("null")
}

// Recheck forgets the stored result, so the self-test runs again at the next chance (a `recheck` order).
func (m *Manager) Recheck(ctx context.Context) {
	m.init()
	_ = os.Remove(m.selftestPath())
	m.Due(ctx)
}

// Due starts the self-test when it is owed and the machine is free: bases are held, and no result was
// proved with what the machine has now. The agent calls it every heartbeat; it returns at once.
func (m *Manager) Due(ctx context.Context) {
	m.init()
	if m.Launcher == nil || len(m.Packs) == 0 || len(m.held()) == 0 {
		return
	}
	if s, ok := m.saved(); ok && s.Key == m.testKey() {
		return
	}
	if m.Paused != nil && m.Paused() {
		return
	}
	if m.Limits != nil {
		if l := m.Limits(); l != nil && l.NoTraining && l.NoChat {
			return // it may do nothing here: nothing to prove
		}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cur != nil || m.chore != "" || ctx.Err() != nil {
		return
	}
	m.chore = "selftest"
	m.wg.Add(1)
	go func() {
		defer m.wg.Done()
		key := m.testKey()
		res := m.selftest(ctx)
		if ctx.Err() == nil { // cut short by the program stopping: owed again at the next start
			if err := writeJSON(m.selftestPath(), savedTest{Key: key, Result: res}); err != nil {
				m.Log.Error("self-test not saved", "error", err.Error())
			}
			m.Log.Info("self-test", "state", res.State, "proved", strings.Join(res.Proved, ","))
		}
		m.mu.Lock()
		m.chore = ""
		m.mu.Unlock()
	}()
}

// selftest runs each pack's self-test on every held base, and joins what they proved: a machine has
// passed when any pack proved something. It fails, with the first pack's reason, when none did.
func (m *Manager) selftest(ctx context.Context) SelfTest {
	out := SelfTest{State: "failed", At: time.Now().UTC().Format(time.RFC3339), Proved: []string{}}
	bases := m.held()
	var reqBases []map[string]any
	mounts := []Mount{}
	for _, b := range bases {
		dir := m.baseDir(b.RepoID, b.Revision)
		reqBases = append(reqBases, map[string]any{
			"repo_id": b.RepoID, "revision": b.Revision, "path": dir, "params_b": b.ParamsB,
		})
		mounts = append(mounts, Mount{Path: dir})
	}
	largest := 0.0
	for _, b := range bases {
		largest = math.Max(largest, b.ParamsB)
	}
	proved := map[string]bool{}
	var failed *engine.Event
	var limits *protocol.Limits
	if m.Limits != nil {
		limits = m.Limits()
	}
	for _, eng := range sortedKeys(m.Packs) {
		// The machine's own policy is the last word (R1.7): a trainer's self-test trains, so a machine
		// that allows no training runs none, and one that allows no chat runs no server's.
		if limits != nil && (limits.NoTraining && strings.HasPrefix(eng, "train-") ||
			limits.NoChat && strings.HasPrefix(eng, "serve-")) {
			continue
		}
		res, ev := m.selftestPack(ctx, eng, m.Packs[eng], reqBases, mounts)
		if ctx.Err() != nil {
			return out
		}
		if ev != nil {
			if failed == nil {
				failed = ev
			}
			continue
		}
		for _, p := range res.Proved {
			proved[p] = true
		}
		// Never more than the largest base it was given: proved, not claimed.
		out.TrainUpToB = maxSize(out.TrainUpToB, res.TrainUpToB, largest)
		out.RunUpToB = maxSize(out.RunUpToB, res.RunUpToB, largest)
		if res.FirstWordMS != nil && *res.FirstWordMS >= 0 &&
			(out.FirstWordMS == nil || *res.FirstWordMS < *out.FirstWordMS) {
			out.FirstWordMS = res.FirstWordMS
		}
	}
	for _, p := range []string{"run", "train"} {
		if proved[p] {
			out.Proved = append(out.Proved, p)
		}
	}
	if len(out.Proved) > 0 {
		out.State = "passed"
		return out
	}
	reason, detail := "other", "No engine on this machine passed its self-test."
	if failed != nil {
		if engine.SelftestReasons[failed.Reason] {
			reason = failed.Reason
		}
		if failed.Detail != "" {
			detail = failed.Detail
		}
	}
	if r := []rune(detail); len(r) > 200 {
		detail = string(r[:200])
	}
	out.Reason, out.Detail = &reason, &detail
	return out
}

// selftestPack runs one pack's self-test. It returns the result, or the failing event (one is made up
// when the pack could not start or broke the SPEC).
func (m *Manager) selftestPack(
	ctx context.Context, eng, image string, bases []map[string]any, mounts []Mount,
) (engine.SelftestResult, *engine.Event) {
	fail := func(detail string) (engine.SelftestResult, *engine.Event) {
		return engine.SelftestResult{}, &engine.Event{T: "error", Code: "selftest_failed", Reason: "other", Detail: detail}
	}
	ctx, cancel := context.WithTimeout(ctx, selftestTimeout)
	defer cancel()
	if puller, ok := m.Launcher.(interface {
		Pull(context.Context, string) error
	}); ok && strings.Contains(image, "@") {
		if err := puller.Pull(ctx, image); err != nil {
			m.Log.Warn("self-test: pack image", "engine", eng, "error", err.Error())
			return fail("This machine could not get the " + eng + " engine.")
		}
	}
	name := "ligax-selftest-" + eng
	m.Launcher.Remove(name)
	defer m.Launcher.Remove(name)
	cmd, err := m.Launcher.Command(image, name, mounts)
	if err == nil {
		if p, ok := m.Launcher.(interface{ Prepare([]Mount) error }); ok {
			err = p.Prepare(mounts)
		}
	}
	if err != nil {
		m.Log.Error("self-test: pack command", "engine", eng, "error", err.Error())
		return fail("This machine could not start the " + eng + " engine.")
	}
	req := map[string]any{"v": 1, "bases": bases, "agent_message_tokens": agentMessageTokens}
	limit := m.memoryCap()
	if limit > 0 {
		req["memory_cap_bytes"] = limit
	}
	run, err := engine.Pack{Command: cmd, MemoryLimit: uint64(max(limit, 0))}.Start(ctx, "selftest", req)
	if err != nil {
		m.Log.Error("self-test: pack start", "engine", eng, "error", err.Error())
		return fail("This machine could not start the " + eng + " engine.")
	}
	run.Discard() // progress is not shown: the machine reads `running` until it ends
	end := run.Final()
	if end.T != "result" {
		if end.Code == "selftest_failed" || end.Code == "no_gpu" {
			if end.Code == "no_gpu" {
				end.Reason = "no_gpu"
			}
			return engine.SelftestResult{}, &end
		}
		return fail("The " + eng + " engine's self-test ended without a result.")
	}
	var res engine.SelftestResult
	if end.Decode(&res) != nil {
		return fail("The " + eng + " engine's self-test result could not be read.")
	}
	return res, nil
}

// testKey names what a result was proved with: this program, each pack, each base.
func (m *Manager) testKey() string {
	h := sha256.New()
	fmt.Fprintf(h, "v1\x00%s\x00", m.Version)
	for _, eng := range sortedKeys(m.Packs) {
		fmt.Fprintf(h, "pack\x00%s\x00%s\x00", eng, m.Packs[eng])
	}
	bases := m.held()
	sort.Slice(bases, func(i, j int) bool {
		return bases[i].RepoID+"@"+bases[i].Revision < bases[j].RepoID+"@"+bases[j].Revision
	})
	for _, b := range bases {
		fmt.Fprintf(h, "base\x00%s\x00%s\x00", b.RepoID, b.Revision)
	}
	if m.Limits != nil {
		if l := m.Limits(); l != nil && l.MemoryCap > 0 {
			fmt.Fprintf(h, "cap\x00%d\x00", l.MemoryCap) // a smaller cap may train less
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

func (m *Manager) saved() (savedTest, bool) {
	var s savedTest
	b, err := os.ReadFile(m.selftestPath())
	if err != nil || json.Unmarshal(b, &s) != nil || s.Key == "" {
		return s, false
	}
	return s, true
}

// countParams adds up the elements of every tensor in the base's safetensors files, from their headers
// alone. That is the base's size as the files say it, not as its name suggests.
func countParams(dir string) (float64, error) {
	names, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if err != nil || len(names) == 0 {
		return 0, errors.New("no safetensors files")
	}
	var total float64
	for _, name := range names {
		n, err := tensorElements(name)
		if err != nil {
			return 0, err
		}
		total += n
	}
	return math.Round(total/1e8) / 10, nil // billions, to one decimal
}

// maxHeader bounds a safetensors header: a large model's is a few MB.
const maxHeader = 100 << 20

func tensorElements(path string) (float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	var n uint64
	if err := binary.Read(f, binary.LittleEndian, &n); err != nil {
		return 0, err
	}
	if n == 0 || n > maxHeader {
		return 0, errors.New("safetensors header size out of range")
	}
	head := make([]byte, n)
	if _, err := io.ReadFull(f, head); err != nil {
		return 0, err
	}
	var tensors map[string]json.RawMessage
	if err := json.Unmarshal(head, &tensors); err != nil {
		return 0, err
	}
	var total float64
	for name, raw := range tensors {
		if name == "__metadata__" {
			continue
		}
		var t struct {
			Shape []int64 `json:"shape"`
		}
		if err := json.Unmarshal(raw, &t); err != nil {
			return 0, err
		}
		e := 1.0
		for _, d := range t.Shape {
			if d < 0 {
				return 0, errors.New("negative tensor dimension")
			}
			e *= float64(d)
		}
		total += e
	}
	return total, nil
}

func maxSize(cur, got *float64, ceiling float64) *float64 {
	if got == nil || *got <= 0 || math.IsNaN(*got) {
		return cur
	}
	v := math.Min(*got, ceiling)
	if cur == nil || v > *cur {
		return &v
	}
	return cur
}

func sortedKeys(m map[string]string) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func writeJSON(path string, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
