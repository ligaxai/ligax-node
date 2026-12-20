package check

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// What `check` may offer to install on Linux, after asking (R1.8): Docker Engine and NVIDIA's Container
// Toolkit, from their makers' own package repositories, with the steps their install guides give
// (docs.docker.com/engine/install, docs.nvidia.com/datacenter/cloud-native/container-toolkit, read
// 2026-12-21). It never installs, removes or changes the GPU driver: it says which version is needed.

// MinDriver is the oldest NVIDIA driver branch the engines run on. The CUDA packs are built with CUDA 13,
// and NVIDIA's minor-version compatibility table gives ">= 580" for every CUDA 13.x.
const MinDriver = 580

// DriverProblem says whether the driver nvidia-smi reports is too old for the engines; "" when it is new
// enough or cannot be read (no GPU says so in its own line).
func DriverProblem(version string) *Problem {
	major, err := strconv.Atoi(strings.SplitN(strings.TrimSpace(version), ".", 2)[0])
	if err != nil || major >= MinDriver {
		return nil
	}
	return &Problem{Note, fmt.Sprintf("The NVIDIA driver is %s; LigaX's engines need %d or newer (CUDA 13).",
		strings.TrimSpace(version), MinDriver),
		"Update it through your distribution's driver packages. This program never installs or changes the driver."}
}

// Need is what is missing that `check` can install.
type Need struct {
	Docker  bool
	Toolkit bool // only on a machine with an NVIDIA GPU
}

func (n Need) Any() bool { return n.Docker || n.Toolkit }

// Needs looks at a Linux machine; elsewhere nothing is installed this way.
func Needs(e Env) Need {
	if e.GOOS != "linux" || e.LookPath == nil {
		return Need{}
	}
	var n Need
	if _, err := e.LookPath("docker"); err != nil {
		n.Docker = true
	}
	if _, err := e.LookPath("nvidia-smi"); err == nil {
		if _, err := e.LookPath("nvidia-ctk"); err != nil {
			n.Toolkit = true
		}
	}
	return n
}

// ErrNoRecipe is a distribution with no install steps here; the person follows the makers' guides.
var ErrNoRecipe = errors.New("no install steps for this Linux distribution")

// ErrUserName is a user name too unusual to put in a root script (a directory account such as
// "j.smith@corp"); the steps are offered without adding it to the docker group, which the person does.
var ErrUserName = errors.New("user name not put in the install steps")

// OtherDocker says whether the docker on the PATH is one the steps cannot configure: Docker from a snap
// (its unit is snap.docker.dockerd and it does not read /etc/docker/daemon.json) or podman's docker
// command. path is where docker is on the PATH, real the same with links followed (a snap's command is a
// link from /snap/bin to /usr/bin/snap, so both are looked at); version is `docker --version`.
func OtherDocker(path, real, version string) bool {
	return strings.HasPrefix(path, "/snap/") || strings.HasPrefix(real, "/snap/") || filepath.Base(real) == "snap" ||
		strings.Contains(strings.ToLower(version), "podman")
}

// Guides are where to read the steps by hand.
const Guides = "https://docs.docker.com/engine/install/ and " +
	"https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"

// OSRelease reads /etc/os-release style KEY=value lines.
func OSRelease(r io.Reader) map[string]string {
	out := map[string]string{}
	s := bufio.NewScanner(r)
	for s.Scan() {
		k, v, ok := strings.Cut(strings.TrimSpace(s.Text()), "=")
		if !ok || strings.HasPrefix(k, "#") {
			continue
		}
		out[k] = strings.Trim(v, `"'`)
	}
	return out
}

var (
	codename = regexp.MustCompile(`^[a-z][a-z0-9-]{1,31}$`)
	userName = regexp.MustCompile(`^[a-z_][a-z0-9_-]{0,31}\$?$`)
)

// Script is the root shell script that installs what n says is missing on this distribution. user, when
// not root, is added to the docker group: the program runs packs with Docker as that user, and the group
// lets it (as much power over the machine as root, which the question says).
func Script(n Need, osr map[string]string, user string) (string, error) {
	if !n.Any() {
		return "", nil
	}
	if n.Docker && user != "" && user != "root" && !userName.MatchString(user) {
		return "", ErrUserName
	}
	family, dist, suite := family(osr)
	if family == "" {
		return "", ErrNoRecipe
	}
	if family == "apt" && !codename.MatchString(suite) {
		return "", ErrNoRecipe
	}
	var b strings.Builder
	w := func(lines ...string) {
		for _, l := range lines {
			b.WriteString(l + "\n")
		}
	}
	w("set -eu")
	switch family {
	case "apt":
		w("apt-get update", "apt-get install -y ca-certificates curl gnupg")
		if n.Docker {
			w("install -m 0755 -d /etc/apt/keyrings",
				"curl -fsSL https://download.docker.com/linux/"+dist+"/gpg -o /etc/apt/keyrings/docker.asc",
				"chmod a+r /etc/apt/keyrings/docker.asc",
				"cat > /etc/apt/sources.list.d/docker.sources <<EOF",
				"Types: deb",
				"URIs: https://download.docker.com/linux/"+dist,
				"Suites: "+suite,
				"Components: stable",
				"Architectures: $(dpkg --print-architecture)",
				"Signed-By: /etc/apt/keyrings/docker.asc",
				"EOF",
				"apt-get update",
				"apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin")
		}
		if n.Toolkit {
			w("curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg",
				"curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' > /etc/apt/sources.list.d/nvidia-container-toolkit.list",
				"apt-get update",
				"apt-get install -y nvidia-container-toolkit")
		}
	case "dnf":
		if n.Docker {
			if dist == "fedora" {
				// A minimal image may not carry the config-manager plugin; Docker's guide installs it first.
				w("dnf -y install dnf-plugins-core",
					"dnf config-manager addrepo --from-repofile https://download.docker.com/linux/fedora/docker-ce.repo")
			} else {
				w("dnf -y install dnf-plugins-core",
					"dnf config-manager --add-repo https://download.docker.com/linux/rhel/docker-ce.repo")
			}
			w("dnf install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin")
		}
		if n.Toolkit {
			w("curl -fsSL https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo > /etc/yum.repos.d/nvidia-container-toolkit.repo",
				"dnf install -y nvidia-container-toolkit")
		}
	}
	w("systemctl enable --now docker")
	if n.Toolkit {
		w("nvidia-ctk runtime configure --runtime=docker", "systemctl restart docker")
	}
	if n.Docker && user != "" && user != "root" {
		w("usermod -aG docker " + user)
	}
	return b.String(), nil
}

// family is the package family, the maker's name for the distribution, and (apt) its release codename.
// Only what Docker supports by name: Ubuntu and Debian (and derivatives that say which Ubuntu they are
// built on), Fedora and RHEL.
func family(osr map[string]string) (fam, dist, suite string) {
	id, like := osr["ID"], " "+osr["ID_LIKE"]+" "
	switch {
	case id == "ubuntu" || (strings.Contains(like, " ubuntu ") && osr["UBUNTU_CODENAME"] != ""):
		suite = osr["UBUNTU_CODENAME"]
		if suite == "" {
			suite = osr["VERSION_CODENAME"]
		}
		return "apt", "ubuntu", suite
	case id == "debian":
		return "apt", "debian", osr["VERSION_CODENAME"]
	case id == "fedora":
		return "dnf", "fedora", ""
	case id == "rhel":
		return "dnf", "rhel", ""
	}
	return "", "", ""
}

// Question is what the person is asked before anything is installed, with what it will do. running is
// how many containers run now, -1 when Docker cannot say (most often: this user may not use it yet);
// asRoot leaves out sudo; group says whether the user joins the docker group.
func Question(n Need, running int, asRoot, group bool) string {
	var what []string
	if n.Docker {
		what = append(what, "Docker Engine")
	}
	if n.Toolkit {
		what = append(what, "NVIDIA's Container Toolkit")
	}
	q := "Install " + strings.Join(what, " and ") + " now, from their makers' package repositories? " +
		"It runs the commands above as root"
	if asRoot {
		q += "."
	} else {
		q += " (sudo asks for the password)."
	}
	if group {
		q += " The user running this program joins the docker group, which can control this machine like root."
	}
	// The toolkit's last step restarts Docker, which stops every container: said whenever it applies, also
	// when the count is unknown, never left out because Docker would not answer.
	switch {
	case n.Toolkit && running > 0:
		q += fmt.Sprintf(" Docker restarts: the %d container(s) running now stop and start again only if they are set to.", running)
	case n.Toolkit && running < 0:
		q += " Docker restarts: any container running now stops and starts again only if it is set to."
	}
	return q + " The GPU driver is not touched. [y/N] "
}

// Ask reads one answer; only y or yes is yes.
func Ask(in io.Reader, out io.Writer, q string) bool {
	fmt.Fprint(out, q)
	line, _ := bufio.NewReader(in).ReadString('\n')
	a := strings.ToLower(strings.TrimSpace(line))
	return a == "y" || a == "yes"
}

// IsTerminal says whether f is a terminal: an install is offered only to a person, never in a script.
func IsTerminal(f *os.File) bool {
	st, err := f.Stat()
	return err == nil && st.Mode()&os.ModeCharDevice != 0
}
