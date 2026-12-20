package check

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

func look(found ...string) func(string) (string, error) {
	return func(name string) (string, error) {
		for _, f := range found {
			if f == name {
				return "/usr/bin/" + name, nil
			}
		}
		return "", errors.New("not found")
	}
}

func TestOnlyLinuxIsOfferedAnInstallAndTheToolkitOnlyWithAGPU(t *testing.T) {
	cases := []struct {
		goos  string
		found []string
		want  Need
	}{
		{"linux", nil, Need{Docker: true}},
		{"linux", []string{"nvidia-smi"}, Need{Docker: true, Toolkit: true}},
		{"linux", []string{"nvidia-smi", "docker"}, Need{Toolkit: true}},
		{"linux", []string{"nvidia-smi", "docker", "nvidia-ctk"}, Need{}},
		{"darwin", nil, Need{}},
		{"windows", []string{"nvidia-smi"}, Need{}},
	}
	for _, c := range cases {
		if got := Needs(Env{GOOS: c.goos, LookPath: look(c.found...)}); got != c.want {
			t.Errorf("%s %v: got %+v, want %+v", c.goos, c.found, got, c.want)
		}
	}
}

func osr(s string) map[string]string { return OSRelease(strings.NewReader(s)) }

func TestEachDistributionGetsItsMakersSteps(t *testing.T) {
	both := Need{Docker: true, Toolkit: true}
	cases := []struct {
		name, release string
		has           []string
	}{
		{"ubuntu", "ID=ubuntu\nVERSION_CODENAME=noble\nUBUNTU_CODENAME=noble\n",
			[]string{"https://download.docker.com/linux/ubuntu/gpg", "Suites: noble", "apt-get install -y nvidia-container-toolkit"}},
		{"pop", "ID=pop\nID_LIKE=\"ubuntu debian\"\nVERSION_CODENAME=jammy\nUBUNTU_CODENAME=jammy\n",
			[]string{"URIs: https://download.docker.com/linux/ubuntu", "Suites: jammy"}},
		{"debian", "ID=debian\nVERSION_CODENAME=bookworm\n",
			[]string{"https://download.docker.com/linux/debian/gpg", "Suites: bookworm"}},
		{"fedora", "ID=fedora\nVERSION_ID=43\n",
			[]string{"addrepo --from-repofile https://download.docker.com/linux/fedora/docker-ce.repo", "dnf install -y nvidia-container-toolkit"}},
		{"rhel", "ID=\"rhel\"\nID_LIKE=\"fedora\"\nVERSION_ID=\"9.5\"\n",
			[]string{"--add-repo https://download.docker.com/linux/rhel/docker-ce.repo"}},
	}
	for _, c := range cases {
		s, err := Script(both, osr(c.release), "ligax")
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		for _, want := range append(c.has, "set -eu", "nvidia-ctk runtime configure --runtime=docker",
			"systemctl restart docker", "usermod -aG docker ligax") {
			if !strings.Contains(s, want) {
				t.Errorf("%s: no %q in\n%s", c.name, want, s)
			}
		}
	}
}

func TestTheDriverIsNeverInstalledOrChanged(t *testing.T) {
	for _, release := range []string{"ID=ubuntu\nUBUNTU_CODENAME=noble\n", "ID=debian\nVERSION_CODENAME=trixie\n", "ID=fedora\n", "ID=rhel\n"} {
		s, err := Script(Need{Docker: true, Toolkit: true}, osr(release), "root")
		if err != nil {
			t.Fatal(err)
		}
		for _, bad := range []string{"nvidia-driver", "cuda-drivers", "nvidia-dkms", "ubuntu-drivers", ".run", "modprobe", "akmod"} {
			if strings.Contains(s, bad) {
				t.Errorf("the steps touch the driver (%q):\n%s", bad, s)
			}
		}
		if strings.Contains(s, "usermod") {
			t.Error("root was added to the docker group")
		}
	}
}

func TestOnlyWhatIsMissingIsInstalled(t *testing.T) {
	s, _ := Script(Need{Toolkit: true}, osr("ID=ubuntu\nUBUNTU_CODENAME=noble\n"), "ligax")
	if strings.Contains(s, "docker-ce") || strings.Contains(s, "usermod") {
		t.Fatalf("Docker installed though it is there:\n%s", s)
	}
	s, _ = Script(Need{Docker: true}, osr("ID=ubuntu\nUBUNTU_CODENAME=noble\n"), "ligax")
	if strings.Contains(s, "nvidia") {
		t.Fatalf("the toolkit installed on a machine with no NVIDIA GPU:\n%s", s)
	}
	if s, _ := Script(Need{}, osr("ID=ubuntu\n"), "ligax"); s != "" {
		t.Fatalf("steps with nothing missing: %q", s)
	}
}

func TestAnUnknownOrOddSystemGetsNoSteps(t *testing.T) {
	for _, release := range []string{"ID=arch\n", "ID=opensuse-tumbleweed\n", "ID=ubuntu\n", "ID=debian\nVERSION_CODENAME=$(reboot)\n", ""} {
		if _, err := Script(Need{Docker: true}, osr(release), "ligax"); !errors.Is(err, ErrNoRecipe) {
			t.Errorf("%q: got %v", release, err)
		}
	}
	if _, err := Script(Need{Docker: true}, osr("ID=ubuntu\nUBUNTU_CODENAME=noble\n"), "x; rm -rf /"); !errors.Is(err, ErrUserName) {
		t.Error("an odd user name went into the script")
	}
}

func TestNothingIsInstalledWithoutAYes(t *testing.T) {
	for in, want := range map[string]bool{"y\n": true, "YES\n": true, "\n": false, "n\n": false, "sure\n": false, "": false} {
		var out bytes.Buffer
		if got := Ask(strings.NewReader(in), &out, "q? "); got != want {
			t.Errorf("%q: got %v", in, got)
		}
	}
	q := Question(Need{Docker: true, Toolkit: true}, 3, false, true)
	for _, want := range []string{"root", "sudo", "docker group", "3 container(s)", "GPU driver is not touched", "[y/N]"} {
		if !strings.Contains(q, want) {
			t.Errorf("the question does not say %q: %s", want, q)
		}
	}
	if q := Question(Need{Docker: true}, 0, true, false); strings.Contains(q, "sudo") || strings.Contains(q, "docker group") || strings.Contains(q, "restarts") {
		t.Errorf("as root, with no group change and no toolkit: %s", q)
	}
}

func TestTheQuestionSaysDockerRestartsEvenWhenItCannotCountContainers(t *testing.T) {
	// The usual first run: Docker is there, this user may not use it yet, so `docker ps` fails.
	q := Question(Need{Toolkit: true}, -1, false, false)
	if !strings.Contains(q, "Docker restarts") {
		t.Fatalf("the restart is not said: %s", q)
	}
	if q := Question(Need{Toolkit: true}, 0, false, false); strings.Contains(q, "restarts") {
		t.Errorf("no containers run, yet a restart warning: %s", q)
	}
}

func TestAnUnusualUserNameIsLeftOutNotTakenForAnUnknownSystem(t *testing.T) {
	_, err := Script(Need{Docker: true}, osr("ID=ubuntu\nUBUNTU_CODENAME=noble\n"), "j.smith@corp.example.com")
	if !errors.Is(err, ErrUserName) {
		t.Fatalf("got %v", err)
	}
	// Docker is there already: no group change is made, so the name does not matter.
	if _, err := Script(Need{Toolkit: true}, osr("ID=ubuntu\nUBUNTU_CODENAME=noble\n"), "j.smith@corp.example.com"); err != nil {
		t.Fatalf("toolkit only: %v", err)
	}
}

func TestADockerTheStepsCannotSetUpIsNamed(t *testing.T) {
	for _, c := range []struct {
		path, real, version string
		want                bool
	}{
		{"/snap/bin/docker", "/usr/bin/snap", "Docker version 28.1.1", true},               // how snapd installs a command
		{"/var/lib/snapd/snap/bin/docker", "/usr/bin/snap", "Docker version 28.1.1", true}, // Fedora, Arch: only the link's end says snap
		{"/snap/bin/docker", "/snap/docker/2915/bin/docker", "Docker version 28.1.1", true},
		{"/usr/local/bin/docker", "/snap/docker/2915/bin/docker", "Docker version 28.1.1", true},
		{"/usr/bin/docker", "/usr/bin/podman", "podman version 5.4.0", true},
		{"/usr/bin/docker", "/usr/bin/docker", "Docker version 29.1.0, build abc", false},
	} {
		if got := OtherDocker(c.path, c.real, c.version); got != c.want {
			t.Errorf("%s %q: got %v", c.real, c.version, got)
		}
	}
}

func TestADriverOlderThanTheEnginesNeedIsNamed(t *testing.T) {
	if p := DriverProblem("575.57.08"); p == nil || !strings.Contains(p.Text, "580") || !strings.Contains(p.Fix, "never") {
		t.Fatalf("%+v", p)
	}
	for _, v := range []string{"580.65.06", "595.10", "", "N/A"} {
		if p := DriverProblem(v); p != nil {
			t.Errorf("%q: %+v", v, p)
		}
	}
	ps := Run(t.Context(), Env{GOOS: "linux", StateDir: t.TempDir(), LookPath: look("nvidia-smi", "docker", "nvidia-ctk"),
		Exists: func(string) bool { return true }, Driver: "550.120"})
	found := false
	for _, p := range ps {
		found = found || strings.Contains(p.Text, "550.120")
	}
	if !found {
		t.Fatalf("check does not name an old driver: %v", ps)
	}
}
