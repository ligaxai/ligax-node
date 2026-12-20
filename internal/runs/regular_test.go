package runs

import (
	"os"
	"path/filepath"
	"testing"
)

// An adapter file is read only from inside the run's output folder: a folder on the way, or the output
// folder itself, swapped for a link to somewhere else gives nothing.
func TestAnAdapterFileIsReadOnlyFromInsideTheOutputFolder(t *testing.T) {
	run, outside := t.TempDir(), t.TempDir()
	out := filepath.Join(run, "out")
	os.MkdirAll(filepath.Join(out, "adapter"), 0o700)
	os.WriteFile(filepath.Join(out, "adapter", "adapter_config.json"), []byte("{}"), 0o600)
	os.WriteFile(filepath.Join(outside, "adapter_config.json"), []byte("secret"), 0o600)

	f, _, err := openRegular(out, filepath.Join(out, "adapter", "adapter_config.json"))
	if err != nil {
		t.Fatal(err)
	}
	f.Close()

	os.Symlink(outside, filepath.Join(out, "linked"))
	if f, _, err := openRegular(out, filepath.Join(out, "linked", "adapter_config.json")); err == nil {
		f.Close()
		t.Fatal("read through a folder linked outside the output folder")
	}
	if _, _, err := openRegular(out, filepath.Join(outside, "adapter_config.json")); err == nil {
		t.Fatal("read a file outside the output folder")
	}
	os.Rename(out, out+".real")
	os.Symlink(outside, out)
	if _, _, err := openRegular(out, filepath.Join(out, "adapter_config.json")); err == nil {
		t.Fatal("read through an output folder that is a link")
	}
}
