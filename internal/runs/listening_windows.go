package runs

import (
	"encoding/binary"
	"errors"
	"net"
	"unsafe"

	"golang.org/x/sys/windows"
)

var getExtendedTCPTable = windows.NewLazySystemDLL("iphlpapi.dll").NewProc("GetExtendedTcpTable")

const tcpTableOwnerPIDListener = 3 // TCP_TABLE_OWNER_PID_LISTENER

// listeners reads the system's table of listening TCP sockets, IPv4 and IPv6, with the process holding each.
// A pack runs in a Job Object it cannot leave, but the check is by port all the same (CheckListening).
func listeners(ports Ports) ([]listener, error) {
	var ls []listener
	for _, t := range []struct {
		af      uint32
		rowSize int
	}{{windows.AF_INET, 24}, {windows.AF_INET6, 56}} {
		b, err := tcpTable(t.af)
		if err != nil {
			return nil, err
		}
		if len(b) < 4 {
			return nil, errors.New("the TCP table is short")
		}
		n := int(binary.LittleEndian.Uint32(b))
		if 4+n*t.rowSize > len(b) {
			return nil, errors.New("the TCP table is short")
		}
		for i := 0; i < n; i++ {
			r := b[4+i*t.rowSize : 4+(i+1)*t.rowSize]
			var l listener
			if t.af == windows.AF_INET {
				// MIB_TCPROW_OWNER_PID: state, local address, local port (network order), remote address,
				// remote port, owning pid.
				l = listener{addr: net.IP(r[4:8]).String(), port: int(r[8])<<8 | int(r[9]),
					pid: int(binary.LittleEndian.Uint32(r[20:24]))}
			} else {
				// MIB_TCP6ROW_OWNER_PID: local address, scope, local port, remote address, scope, remote
				// port, state, owning pid.
				l = listener{addr: net.IP(r[0:16]).String(), port: int(r[20])<<8 | int(r[21]),
					pid: int(binary.LittleEndian.Uint32(r[52:56]))}
			}
			if l.port == ports.Front || l.port == ports.Inner {
				ls = append(ls, l)
			}
		}
	}
	return ls, nil
}

func tcpTable(af uint32) ([]byte, error) {
	size := uint32(64 << 10)
	for range 4 {
		b := make([]byte, size)
		r, _, _ := getExtendedTCPTable.Call(uintptr(unsafe.Pointer(&b[0])), uintptr(unsafe.Pointer(&size)), 0,
			uintptr(af), tcpTableOwnerPIDListener, 0)
		switch windows.Errno(r) {
		case 0:
			return b, nil
		case windows.ERROR_INSUFFICIENT_BUFFER:
			size += 4 << 10 // it may have grown since
		default:
			return nil, windows.Errno(r)
		}
	}
	return nil, errors.New("the TCP table kept growing")
}

// parentOf is a process's parent, from a snapshot of the processes.
func parentOf(pid int) (int, bool) {
	snap, err := windows.CreateToolhelp32Snapshot(windows.TH32CS_SNAPPROCESS, 0)
	if err != nil {
		return 0, false
	}
	defer windows.CloseHandle(snap)
	var e windows.ProcessEntry32
	e.Size = uint32(unsafe.Sizeof(e))
	for err = windows.Process32First(snap, &e); err == nil; err = windows.Process32Next(snap, &e) {
		if int(e.ProcessID) == pid {
			return int(e.ParentProcessID), true
		}
	}
	return 0, false
}
