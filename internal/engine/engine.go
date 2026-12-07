package engine

const (
	LlamaCPP = "llama.cpp"
	Splash   = "splash"
)

// IsSupported reports whether name is a recognized inference engine name.
func IsSupported(name string) bool {
	return name == LlamaCPP || name == Splash
}

// Supported returns the supported inference engine names in stable order.
func Supported() []string {
	return []string{LlamaCPP, Splash}
}
