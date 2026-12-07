package server

import "sort"

const (
	defaultContextSize = 262144
	defaultTemperature = 1.0
)

// LlamaCPPConfig holds llama.cpp-specific options for a model preset.
type LlamaCPPConfig struct {
	CacheTypeK string
	CacheTypeV string
	DryBase    float64
	DryMulti   float64
	SpecDecode string
	SDModel    string
	LoadMode   string
	LazyMode   string
}

// SplashConfig holds splash-specific options for a model preset.
type SplashConfig struct {
	KVFormat     string
	CachedStates string
	Activations  string
	DisableANE   bool
}

// ModelConfig holds the configuration for a model type.
type ModelConfig struct {
	Engine         string
	Model          string
	ContextSize    int
	Temperature    float64
	TopK           *int
	TopP           *float64
	MinP           *float64
	RepeatPen      *float64
	CypherChatMode bool
	Splash         SplashConfig
	LlamaCPP       LlamaCPPConfig
}

func intPtr(value int) *int {
	return &value
}

func floatPtr(value float64) *float64 {
	return &value
}

var modelConfigs = map[string]ModelConfig{
	"agentic": {
		Engine:      EngineSplash,
		Model:       "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL",
		ContextSize: defaultContextSize,
		Temperature: defaultTemperature,
		TopK:        intPtr(20),
		TopP:        floatPtr(0.95),
		MinP:        floatPtr(0.0),
		Splash: SplashConfig{
			KVFormat:     "bf16",
			CachedStates: "exact",
			Activations:  "bf16",
			DisableANE:   true,
		},
		LlamaCPP: LlamaCPPConfig{
			SpecDecode: "MTP",
			SDModel:    "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL",
			LoadMode:   "mmap",
			LazyMode:   "on",
		},
	},
	"thinking": {
		Engine:      EngineSplash,
		Model:       "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-Q8_K_XL",
		ContextSize: defaultContextSize,
		Temperature: defaultTemperature,
		TopK:        intPtr(0),
		TopP:        floatPtr(1.0),
		MinP:        floatPtr(0.06),
		LlamaCPP: LlamaCPPConfig{
			SpecDecode: "MTP",
			LoadMode:   "mlock",
			LazyMode:   "off",
		},
	},
	"writing": {
		Engine:         EngineLlamaCPP,
		Model:          "llmfan46/gemma-4-Ortenzya-The-Creative-Wordsmith-31B-it-uncensored-heretic-GGUF:Q4_K_M",
		ContextSize:    defaultContextSize,
		Temperature:    defaultTemperature,
		TopK:           intPtr(0),
		TopP:           floatPtr(1.0),
		MinP:           floatPtr(0.03),
		RepeatPen:      floatPtr(1.1),
		CypherChatMode: true,
		LlamaCPP: LlamaCPPConfig{
			DryBase:    2.0,
			DryMulti:   0.8,
			SpecDecode: "none",
			LoadMode:   "mlock",
			LazyMode:   "off",
		},
	},
	"rp": {
		Engine:         EngineLlamaCPP,
		Model:          "synthetic0x/Qwen4-35B-A3B-Heretic-GGUF:Q4_K_M",
		ContextSize:    defaultContextSize,
		Temperature:    defaultTemperature,
		TopK:           intPtr(0),
		TopP:           floatPtr(1.0),
		MinP:           floatPtr(0.03),
		RepeatPen:      floatPtr(1.1),
		CypherChatMode: true,
		LlamaCPP: LlamaCPPConfig{
			DryBase:    2.0,
			DryMulti:   0.8,
			SpecDecode: "MTP",
			LoadMode:   "mmap",
			LazyMode:   "on",
		},
	},
	"va": {
		Engine:         EngineLlamaCPP,
		Model:          "unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL",
		ContextSize:    defaultContextSize,
		Temperature:    defaultTemperature,
		TopK:           intPtr(64),
		TopP:           floatPtr(0.95),
		MinP:           floatPtr(0.0),
		CypherChatMode: true,
		LlamaCPP: LlamaCPPConfig{
			SpecDecode: "MTP",
			LoadMode:   "mlock",
			LazyMode:   "off",
		},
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
