package runs

// openFlags: Windows has no O_NOFOLLOW; the root keeps a link from leading out (regular.go), and the file
// must still be regular once open.
const openFlags = 0
