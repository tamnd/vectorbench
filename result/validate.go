package result

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"fmt"
	"sync"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// schemaDoc is the JSON Schema (draft 2020-12) the harness validates every
// artifact against before publishing. It is checked into the repo and versioned
// alongside the code, so a record and the schema it claims to satisfy are always
// from the same generation. See bench spec doc 08 section 9.2.
//
//go:embed schema/result-v1.schema.json
var schemaDoc []byte

const schemaURL = "https://vectorbench.tamnd.dev/schema/result-v1.schema.json"

var (
	compiledOnce sync.Once
	compiled     *jsonschema.Schema
	compileErr   error
)

// compiledSchema lazily compiles the embedded schema once. Compilation is
// deferred so a binary that never validates pays nothing for it.
func compiledSchema() (*jsonschema.Schema, error) {
	compiledOnce.Do(func() {
		doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(schemaDoc))
		if err != nil {
			compileErr = err
			return
		}
		c := jsonschema.NewCompiler()
		if err := c.AddResource(schemaURL, doc); err != nil {
			compileErr = err
			return
		}
		compiled, compileErr = c.Compile(schemaURL)
	})
	return compiled, compileErr
}

// Validate checks one record against the V1 JSON Schema. Validation is not
// optional in the publish path: report and the leaderboard generator refuse to
// emit from a record that fails, so an invalid record can never reach the site. A
// failure is loud, carrying the schema rule that failed, never a silent drop. On
// top of the schema it also enforces the failure/flag agreement rule (doc 08
// section 1.6): a record with a failure must also carry a disqualify flag, which
// JSON Schema alone cannot express.
func (r *MeasurementRecord) Validate() error {
	sch, err := compiledSchema()
	if err != nil {
		return fmt.Errorf("compile result schema: %w", err)
	}
	b, err := json.Marshal(r)
	if err != nil {
		return err
	}
	inst, err := jsonschema.UnmarshalJSON(bytes.NewReader(b))
	if err != nil {
		return err
	}
	if err := sch.Validate(inst); err != nil {
		return fmt.Errorf("record %s failed schema validation: %w", r.RecordID, err)
	}
	if r.Failure != nil && !Disqualifies(r.Flags) {
		return fmt.Errorf("record %s has a failure but no disqualify flag; the two paths must agree", r.RecordID)
	}
	return nil
}

// ValidateBytes validates a raw JSON record, the path report and CI use when
// reading files that could have been hand-edited or produced by an older
// generation.
func ValidateBytes(line []byte) error {
	sch, err := compiledSchema()
	if err != nil {
		return fmt.Errorf("compile result schema: %w", err)
	}
	inst, err := jsonschema.UnmarshalJSON(bytes.NewReader(line))
	if err != nil {
		return err
	}
	if err := sch.Validate(inst); err != nil {
		return fmt.Errorf("record failed schema validation: %w", err)
	}
	return nil
}
