package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"runtime"
	"strconv"
	"time"
)

// MaxBody is the largest chat body accepted: an agent's messages and tools, with room to spare.
const MaxBody = 16 << 20

// DrainTimeout is how long running answers may finish after a stop. With llama-server's polite stop
// (up to 5 s) it stays well inside SPEC's 30 s, after which the program kills the whole group.
const DrainTimeout = 20 * time.Second

// serve loads the base and adapters, answers chats on 127.0.0.1:<port> until told to stop, then lets
// running answers finish and ends llama-server. It returns only on a failure; a clean stop exits 0
// with no final event (SPEC "serve").
func serve(ctx context.Context, req Request) error {
	base, err := BaseFile(req.Base.Path)
	if err != nil {
		return err
	}
	if req.MemoryCapBytes > 0 {
		if st, err := os.Stat(base); err == nil && st.Size() > req.MemoryCapBytes {
			return &Problem{Code: "out_of_memory", Message: "the base is larger than the memory this pack may use"}
		}
	}
	var adapters []string
	for _, a := range req.Adapters {
		f, err := AdapterFile(a.Dir)
		if err != nil {
			return err
		}
		adapters = append(adapters, f)
	}
	// Listen first: a port that is taken is the program's to know before anything loads.
	ln, p := listen(req.Port)
	if p != nil {
		return p
	}
	l, err := startLlama(ctx, base, adapters)
	if err != nil {
		ln.Close()
		return err
	}
	srv := &http.Server{Handler: proxy(l, NewRouter(req), req.Port), ReadHeaderTimeout: 10 * time.Second}
	served := make(chan error, 1)
	go func() { served <- srv.Serve(ln) }()
	emit(map[string]any{"t": "ready", "port": req.Port})

	select {
	case <-ctx.Done():
		drain, cancel := context.WithTimeout(context.Background(), DrainTimeout)
		_ = srv.Shutdown(drain) // waits for running answers, streams included
		cancel()
		l.stop()
		os.Exit(0)
	case <-l.exited:
		_ = srv.Close()
		return &Problem{Code: "failed", Message: "the model server stopped"}
	case err := <-served:
		l.stop()
		return &Problem{Code: "failed", Message: "the chat server stopped: " + err.Error()}
	}
	return nil
}

// proxy is the one route the program needs: POST /v1/chat/completions, with `lora` set by the router.
// Nothing else of llama-server's (slots, props, adapter changes, tokenize) is reachable through it, and
// llama-server itself answers only callers holding this run's key.
//
// Only the program calls it, so a request from a web page is refused: any Origin header, or a Host
// that is not this port on loopback (DNS rebinding). Browsers always send Origin on a cross-site POST.
func proxy(l *llama, rt Router, port int) http.Handler {
	hosts := map[string]bool{fmt.Sprintf("127.0.0.1:%d", port): true, fmt.Sprintf("localhost:%d", port): true}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Origin") != "" || !hosts[r.Host] {
			apiError(w, http.StatusForbidden, "forbidden", "only this machine's program may call this server")
			return
		}
		body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, MaxBody))
		var tooLarge *http.MaxBytesError
		switch {
		case errors.As(err, &tooLarge):
			apiError(w, http.StatusRequestEntityTooLarge, "too_large", "the message is too large")
			return
		case err != nil: // the caller went away mid-message
			apiError(w, http.StatusBadRequest, "bad_request", "the message was cut off")
			return
		}
		out, err := rt.Rewrite(body)
		switch {
		case errors.Is(err, ErrUnknownModel):
			apiError(w, http.StatusNotFound, "model_not_found", "this machine does not serve that model")
			return
		case err != nil:
			apiError(w, http.StatusBadRequest, "bad_request", "the body must be a JSON object")
			return
		}
		up := l.post(r.Context(), "/v1/chat/completions", out)
		if a := r.Header.Get("Accept"); a != "" {
			up.Header.Set("Accept", a)
		}
		res, err := l.client.Do(up)
		if err != nil {
			apiError(w, http.StatusBadGateway, "unavailable", "the model server did not answer")
			return
		}
		defer res.Body.Close()
		for _, h := range []string{"Content-Type", "Cache-Control"} {
			if v := res.Header.Get(h); v != "" {
				w.Header().Set(h, v)
			}
		}
		w.WriteHeader(res.StatusCode)
		stream(w, res.Body)
	})
	return mux
}

// stream copies an answer as it comes, flushing each piece, so streamed words reach the caller at once.
func stream(w http.ResponseWriter, body io.Reader) {
	flusher, _ := w.(http.Flusher)
	buf := make([]byte, 32<<10)
	for {
		n, err := body.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if err != nil {
			return
		}
	}
}

func apiError(w http.ResponseWriter, status int, code, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	fmt.Fprintf(w, `{"error":{"code":%q,"message":%q}}`, code, message)
}

// listen is the pack's own socket on 127.0.0.1:port. On a Mac `ligax-node pack-exec` has already opened it,
// at LIGAX_LISTEN_FD, because the pack's sandbox lets it bind nothing; on Windows the program opens it and the
// pack inherits it, LIGAX_LISTEN_FD then being its handle (engine/SPEC.md). It is used only if it is that very
// address.
func listen(port int) (net.Listener, *Problem) {
	want := fmt.Sprintf("127.0.0.1:%d", port)
	fd := os.Getenv("LIGAX_LISTEN_FD")
	if fd == "" {
		ln, err := net.Listen("tcp", want)
		if err != nil {
			return nil, &Problem{Code: "failed", Message: fmt.Sprintf("port %d is taken", port)}
		}
		return ln, nil
	}
	n, err := strconv.Atoi(fd)
	// On Unix 0 to 2 are the standard streams; a Windows handle is any number but 0.
	if err != nil || n < 1 || (n < 3 && runtime.GOOS != "windows") {
		return nil, &Problem{Code: "failed", Message: "LIGAX_LISTEN_FD is not a socket"}
	}
	f := os.NewFile(uintptr(n), "listen")
	ln, err := net.FileListener(f) // a copy, closed on exec; the original is closed so no child holds it
	f.Close()
	if err != nil {
		return nil, &Problem{Code: "failed", Message: "LIGAX_LISTEN_FD is not a socket"}
	}
	if ln.Addr().String() != want {
		ln.Close()
		return nil, &Problem{Code: "failed", Message: "the socket the program opened is not " + want}
	}
	return ln, nil
}
