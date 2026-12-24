package server

import "sort"

const (
	defaultContextSize = 262144
	defaultTemperature = 1.0
)

// SplashConfig holds splash-specific options for a model preset.
type SplashConfig struct {
	KVFormat     string
	CachedStates string
	Activations  string
	DisableANE   bool
}

// ModelConfig holds the configuration for a model type.
// Presets default to llama.cpp; a non-nil Splash enables Splash on Apple Silicon (darwin/arm64).
type ModelConfig struct {
	Model          string
	ContextSize    int
	Temperature    float64
	TopK           *int
	TopP           *float64
	MinP           *float64
	RepeatPen      *float64
	CypherChatMode bool

	// llama.cpp options (default engine)
	CacheTypeK string
	CacheTypeV string
	DryBase    float64
	DryMulti   float64
	SpecDecode string
	SDModel    string
	LoadMode   string
	LazyMode   string

	// Splash opts the preset into Splash on Apple Silicon; nil always uses llama.cpp.
	Splash *SplashConfig
}

func intPtr(value int) *int {
	return &value
}

func floatPtr(value float64) *float64 {
	return &value
}

var modelConfigs = map[string]ModelConfig{
	"agentic": {
		Model:       "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K",
		ContextSize: defaultContextSize,
		Temperature: defaultTemperature,
		TopK:        intPtr(64),
		TopP:        floatPtr(0.95),
		MinP:        floatPtr(0.0),
		SpecDecode:  "DFlash2",
		LoadMode:    "mlock",
		LazyMode:    "off",
		Splash: &SplashConfig{
			KVFormat:    "bf16",
			Activations: "bf16",
		},
	},
	"thinking": {
		Model:       "spellbreak/Muse-Glimmer-1.5-30B-uncensored-GGUF:Q4_K_M",
		ContextSize: defaultContextSize,
		Temperature: defaultTemperature,
		TopK:        intPtr(64),
		TopP:        floatPtr(0.95),
		MinP:        floatPtr(0.0),
		SpecDecode:  "DFlash2",
		SDModel:     "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K",
		LoadMode:    "mlock",
		LazyMode:    "off",
		Splash:      &SplashConfig{}, // use Splash defaults on Apple Silicon
	},
	"writing": {
		Model:          "llmfan46/gemma-4-Ortenzya-The-Creative-Wordsmith-31B-it-uncensored-heretic-GGUF:Q4_K_M",
		ContextSize:    defaultContextSize,
		Temperature:    defaultTemperature,
		TopK:           intPtr(0),
		TopP:           floatPtr(1.0),
		MinP:           floatPtr(0.03),
		RepeatPen:      floatPtr(1.1),
		CypherChatMode: true,
		DryBase:        2.0,
		DryMulti:       0.8,
		SpecDecode:     "none",
		LoadMode:       "mlock",
		LazyMode:       "off",
	},
	"voice": {
		Model:          "unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL",
		ContextSize:    defaultContextSize,
		Temperature:    defaultTemperature,
		TopK:           intPtr(64),
		TopP:           floatPtr(0.95),
		MinP:           floatPtr(0.0),
		CypherChatMode: true,
		SpecDecode:     "MTP",
		LoadMode:       "mlock",
		LazyMode:       "off",
	},
}

// IsSupportedModelType reports whether a model profile exists for the given type.
func IsSupportedModelType(modelType string) bool {
	_, ok := modelConfigs[modelType]
	return ok
}

// SupportedModelTypes returns the configured model profile names in stable order.
func SupportedModelTypes() []string {
	types := make([]string, 0, len(modelConfigs))
	for modelType := range modelConfigs {
		types = append(types, modelType)
	}
	sort.Strings(types)
	return types
}

// CypherChatModelTypes returns the configured profile names that default cypher to chat mode in stable order.
func CypherChatModelTypes() []string {
	types := make([]string, 0, len(modelConfigs))
	for modelType, cfg := range modelConfigs {
		if cfg.CypherChatMode {
			types = append(types, modelType)
		}
	}
	sort.Strings(types)
	return types
}
