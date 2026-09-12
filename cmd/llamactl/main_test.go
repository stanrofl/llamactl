package main

import (
	"math"
	"os"
	"testing"
)

func TestParseIntRejectsTrailingText(t *testing.T) {
	if _, err := parseInt("8888junk"); err == nil {
		t.Fatal("parseInt accepted trailing text")
	}
}

func TestParseFloatRejectsTrailingText(t *testing.T) {
	if _, err := parseFloat("0.7junk"); err == nil {
		t.Fatal("parseFloat accepted trailing text")
	}
}

func TestParseFloatSupportsFiniteValues(t *testing.T) {
	value, err := parseFloat("0.7")
	if err != nil || value != 0.7 || math.IsNaN(value) || math.IsInf(value, 0) {
		t.Fatalf("parseFloat returned %v, %v", value, err)
	}
}

func TestIsUpdateOnlyCommand(t *testing.T) {
	if !isUpdateOnlyCommand([]string{"--update"}) {
		t.Fatal("expected standalone --update to be recognized")
	}
	if isUpdateOnlyCommand([]string{"general", "--update"}) {
		t.Fatal("did not expect a model launch command to be update-only")
	}
}

func TestParseModelCommandDefaultsToGeneralForOptions(t *testing.T) {
	modelType, optionStart := parseModelCommand([]string{"--model", "bartowski/Ling-3.0-tiny-GGUF:Q8_0"})
	if modelType != "general" || optionStart != 0 {
		t.Fatalf("expected options-only command to use general defaults, got type=%q start=%d", modelType, optionStart)
	}
}

func TestParseModelCommandUsesPositionalProfile(t *testing.T) {
	modelType, optionStart := parseModelCommand([]string{"creative", "--model", "org/model"})
	if modelType != "creative" || optionStart != 1 {
		t.Fatalf("expected positional profile to be preserved, got type=%q start=%d", modelType, optionStart)
	}
}

func TestFileExistsRequiresRegularFile(t *testing.T) {
	temporaryDirectory := t.TempDir()
	if fileExists(temporaryDirectory) {
		t.Fatal("expected directory to be rejected as a template file")
	}

	temporaryFile := temporaryDirectory + string(os.PathSeparator) + "template.jinja"
	if err := os.WriteFile(temporaryFile, []byte("template"), 0600); err != nil {
		t.Fatalf("failed to create temporary template: %v", err)
	}
	if !fileExists(temporaryFile) {
		t.Fatal("expected regular template file to be accepted")
	}
}
