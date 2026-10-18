package terminal

import "os"

var (
	ColorReset  = "\033[0m"
	ColorRed    = "\033[31m"
	ColorCyan   = "\033[36m"
	ColorYellow = "\033[33m"
	ColorGreen  = "\033[32m"
	ColorBlue   = "\033[34m"
	ColorGray   = "\033[90m"
)

func init() {
	if os.Getenv("NO_COLOR") == "" && isTerminal(os.Stdout) {
		return
	}
	for _, color := range []*string{&ColorReset, &ColorRed, &ColorCyan, &ColorYellow, &ColorGreen, &ColorBlue, &ColorGray} {
		*color = ""
	}
}

func isTerminal(file *os.File) bool {
	info, err := file.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}
