// Package protocol is version 1 of how a machine running ligax-node talks to Wedge and to the chat
// relays. SPEC.md is the contract; this package is its Go implementation, and testdata/vectors holds
// byte-exact examples every other implementation (Wedge's included) must also pass.
package protocol

import (
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/base32"
	"encoding/base64"
	"errors"
	"fmt"
	"strings"
)

// Version is the protocol version this package speaks.
const Version = 1

// B64 is the one base64 used on the wire: URL alphabet, no padding (SPEC "Rules" 6).
var B64 = base64.RawURLEncoding

// MatchCode is the short code people compare on the screen and in the machine's terminal before they
// approve it. It is made from the 32 raw public-key bytes and a salt Wedge sends only after the key
// was committed in the join request, so nobody can search in advance for a key that shows a chosen
// code (SPEC "Identity"). Sixteen characters, 80 bits, so no key can be found for a code fixed in
// advance. A taken-over Wedge picks both salts and so needs only a collision (about 2^40 hashes, inside
// the join answer's time): match v3 (MatchCodeV3) closes that, and this program joins only with v3. v2 is
// kept for a machine that joined with an older program and still waits.
func MatchCode(pub ed25519.PublicKey, salt []byte) (string, error) {
	if len(pub) != ed25519.PublicKeySize {
		return "", fmt.Errorf("public key is %d bytes, want %d", len(pub), ed25519.PublicKeySize)
	}
	if len(salt) < 16 {
		return "", errors.New("match salt must be at least 16 bytes")
	}
	h := sha256.New()
	h.Write([]byte("ligax-node match v2\n"))
	h.Write(salt)
	h.Write(pub)
	s := base32.StdEncoding.EncodeToString(h.Sum(nil))[:16]
	return s[:4] + "-" + s[4:8] + "-" + s[8:12] + "-" + s[12:], nil
}

// MatchNonceSize is the length of the nonce a machine commits to at join (match v3).
const MatchNonceSize = 32

// MatchCommit is what a machine sends in its join request so that a taken-over Wedge cannot pick the salt
// to suit a key of its own (match v3, SPEC "Identity"): the hash of a nonce the machine keeps to itself
// until the salt has come back. Wedge then cannot know the code when it chooses the salt, and the machine's
// nonce is fixed before it knows the salt, so neither side can steer the code.
func MatchCommit(nonce []byte) (string, error) {
	if len(nonce) != MatchNonceSize {
		return "", fmt.Errorf("match nonce is %d bytes, want %d", len(nonce), MatchNonceSize)
	}
	h := sha256.New()
	h.Write([]byte("ligax-node match commit v3\n"))
	h.Write(nonce)
	return B64.EncodeToString(h.Sum(nil)), nil
}

// MatchCodeV3 is the match code of a machine that committed to nonce at join: the salt, the nonce and the
// 32 raw public-key bytes, hashed. Shown and typed as XXXX-XXXX-XXXX-XXXX like MatchCode.
func MatchCodeV3(pub ed25519.PublicKey, salt, nonce []byte) (string, error) {
	if len(pub) != ed25519.PublicKeySize {
		return "", fmt.Errorf("public key is %d bytes, want %d", len(pub), ed25519.PublicKeySize)
	}
	if len(salt) < 16 {
		return "", errors.New("match salt must be at least 16 bytes")
	}
	if len(nonce) != MatchNonceSize {
		return "", fmt.Errorf("match nonce is %d bytes, want %d", len(nonce), MatchNonceSize)
	}
	h := sha256.New()
	h.Write([]byte("ligax-node match v3\n"))
	h.Write(salt)
	h.Write(nonce)
	h.Write(pub)
	s := base32.StdEncoding.EncodeToString(h.Sum(nil))[:16]
	return s[:4] + "-" + s[4:8] + "-" + s[8:12] + "-" + s[12:], nil
}

// ParsePublicKey reads a public key as sent on the wire.
func ParsePublicKey(s string) (ed25519.PublicKey, error) {
	b, err := B64.DecodeString(s)
	if err != nil {
		return nil, errors.New("public key is not base64url without padding")
	}
	if len(b) != ed25519.PublicKeySize {
		return nil, fmt.Errorf("public key is %d bytes, want %d", len(b), ed25519.PublicKeySize)
	}
	return ed25519.PublicKey(b), nil
}

// TokenProof is the exact text a machine signs to ask for an access token (SPEC "Access token").
// Each part is refused if it holds a line break, so one request cannot be read as another.
func TokenProof(machineID, at, nonce string) ([]byte, error) {
	for _, p := range []string{machineID, at, nonce} {
		if p == "" || strings.ContainsAny(p, "\r\n") {
			return nil, errors.New("token proof parts must be non-empty single lines")
		}
	}
	return []byte("ligax-node token v1\n" + machineID + "\n" + at + "\n" + nonce), nil
}

// WithdrawProof is the exact text a waiting machine signs to take back its join (SPEC "Withdraw"). Its
// own first line, so a token proof can never be replayed as a withdraw, or the other way round.
func WithdrawProof(machineID, at, nonce string) ([]byte, error) {
	for _, p := range []string{machineID, at, nonce} {
		if p == "" || strings.ContainsAny(p, "\r\n") {
			return nil, errors.New("withdraw proof parts must be non-empty single lines")
		}
	}
	return []byte("ligax-node withdraw v1\n" + machineID + "\n" + at + "\n" + nonce), nil
}
