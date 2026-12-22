// Package others reports the model servers the machine's administrator lists in the policy file
// (other_models): another program's, shown in LigaX with their health and never controlled (M7b-D1).
// Each is asked one plain GET at its own loopback address; nothing else is read, sent or looked for.
package others

import (
	"context"
	"encoding/json"
	"net/http"
	"sync"
	"time"

	"github.com/ligaxai/ligax-node/internal/policy"
)

// Timeout is how long one health check may take: the heartbeat waits for the slowest.
const Timeout = 2 * time.Second

// client never follows a redirect (which could point off this machine) and never uses a proxy (which
// would carry the request off it).
var client = &http.Client{
	Timeout: Timeout,
	CheckRedirect: func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	},
	Transport: &http.Transport{Proxy: nil, DisableKeepAlives: true, MaxResponseHeaderBytes: 16 << 10},
}

// Check asks each listed server whether it is up: any 2xx answer is "running", anything else
// (no answer, a refusal, an error status, a redirect) is "unreachable". All at once, so the heartbeat
// waits at most Timeout.
func Check(ctx context.Context, list []policy.Other) []string {
	states := make([]string, len(list))
	var wg sync.WaitGroup
	for i, o := range list {
		wg.Add(1)
		go func(i int, o policy.Other) {
			defer wg.Done()
			states[i] = "unreachable"
			ctx, cancel := context.WithTimeout(ctx, Timeout)
			defer cancel()
			req, err := http.NewRequestWithContext(ctx, http.MethodGet, o.URL, nil)
			if err != nil {
				return
			}
			res, err := client.Do(req)
			if err != nil {
				return
			}
			res.Body.Close() // the answer's content is never read
			if res.StatusCode >= 200 && res.StatusCode < 300 {
				states[i] = "running"
			}
		}(i, o)
	}
	wg.Wait()
	return states
}

// Append adds the listed servers to the heartbeat's models (ours first), each with its name and state
// only: never its address (wedge-machines-v1 `started_by_ligax: false`).
func Append(models json.RawMessage, list []policy.Other, states []string) json.RawMessage {
	if len(list) == 0 {
		return models
	}
	var all []json.RawMessage
	if err := json.Unmarshal(models, &all); err != nil {
		all = nil // ours could not be read back: still send theirs
	}
	for i, o := range list {
		b, _ := json.Marshal(map[string]any{
			"name": o.Name, "kind": "other", "base_repo": nil, "revision": nil, "state": states[i],
			"started_by_ligax": false, "adapters": []string{}, "requests_running": nil,
		})
		all = append(all, b)
	}
	out, err := json.Marshal(all)
	if err != nil {
		return models
	}
	return out
}
