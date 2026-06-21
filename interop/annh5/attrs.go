package annh5

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"
)

// encodeAttrMessages turns the attribute map into object-header attribute
// messages, sorted by name so the file is byte-stable across runs. Each value is
// stored as a scalar: a string, a signed 64-bit integer, or an IEEE double.
// ann-benchmarks reads attributes by name, so the order does not matter to it,
// but a stable order keeps two writes of the same data identical.
func encodeAttrMessages(attrs map[string]any) ([][]byte, error) {
	names := make([]string, 0, len(attrs))
	for name := range attrs {
		names = append(names, name)
	}
	sort.Strings(names)

	msgs := make([][]byte, 0, len(names))
	for _, name := range names {
		body, err := attrMessageBody(name, attrs[name])
		if err != nil {
			return nil, err
		}
		msgs = append(msgs, objHeaderMsg(msgAttribute, body))
	}
	return msgs, nil
}

// attrMessageBody encodes one version-1 attribute message body: a header giving
// the name, datatype, and dataspace sizes, then the name, datatype message, and
// dataspace message each padded to 8 bytes, then the scalar value.
func attrMessageBody(name string, value any) ([]byte, error) {
	dtype, valBytes, err := attrDatatype(value)
	if err != nil {
		return nil, fmt.Errorf("annh5: attribute %q: %w", name, err)
	}
	space := dataspaceScalar()

	nameBytes := append([]byte(name), 0)
	namePad := padTo8(nameBytes)
	dtypePad := padTo8(dtype)
	spacePad := padTo8(space)

	b := make([]byte, 8)
	b[0] = 1 // version
	b[1] = 0
	binary.LittleEndian.PutUint16(b[2:4], uint16(len(nameBytes)))
	binary.LittleEndian.PutUint16(b[4:6], uint16(len(dtype)))
	binary.LittleEndian.PutUint16(b[6:8], uint16(len(space)))
	b = append(b, namePad...)
	b = append(b, dtypePad...)
	b = append(b, spacePad...)
	b = append(b, valBytes...)
	return b, nil
}

// attrDatatype returns the datatype message and value bytes for a scalar
// attribute. Booleans are stored as a 0/1 int64, the way ann-benchmarks reads
// batch_mode back as a truthy value.
func attrDatatype(value any) (dtype, val []byte, err error) {
	switch v := value.(type) {
	case string:
		return stringType(len(v)), stringValue(v, len(v)), nil
	case bool:
		return fixedPointType(8, true), int64Value(boolToInt(v)), nil
	case int:
		return fixedPointType(8, true), int64Value(int64(v)), nil
	case int8:
		return fixedPointType(8, true), int64Value(int64(v)), nil
	case int16:
		return fixedPointType(8, true), int64Value(int64(v)), nil
	case int32:
		return fixedPointType(8, true), int64Value(int64(v)), nil
	case int64:
		return fixedPointType(8, true), int64Value(v), nil
	case uint:
		return fixedPointType(8, true), int64Value(int64(v)), nil
	case uint8:
		return fixedPointType(8, true), int64Value(int64(v)), nil
	case uint16:
		return fixedPointType(8, true), int64Value(int64(v)), nil
	case uint32:
		return fixedPointType(8, true), int64Value(int64(v)), nil
	case uint64:
		return fixedPointType(8, true), int64Value(int64(v)), nil
	case float32:
		return floatType(8), float64Value(float64(v)), nil
	case float64:
		return floatType(8), float64Value(v), nil
	default:
		return nil, nil, fmt.Errorf("unsupported attribute type %T", value)
	}
}

// stringType encodes a fixed-length string datatype of n payload bytes plus a
// null terminator, null-terminated and null-padded, the encoding h5py writes for
// a Python str attribute.
func stringType(n int) []byte {
	b := make([]byte, 8)
	b[0] = (1 << 4) | 0x03 // version 1, class 3 (string)
	// bit field byte 0: null-terminate (0x00 in low nibble) and ASCII charset.
	b[1] = 0x00
	binary.LittleEndian.PutUint32(b[4:8], uint32(n+1)) // size includes the terminator
	return b
}

func stringValue(s string, n int) []byte {
	b := make([]byte, n+1)
	copy(b, s)
	return b
}

func int64Value(v int64) []byte {
	b := make([]byte, 8)
	binary.LittleEndian.PutUint64(b, uint64(v))
	return b
}

func float64Value(v float64) []byte {
	b := make([]byte, 8)
	binary.LittleEndian.PutUint64(b, math.Float64bits(v))
	return b
}

func padTo8(b []byte) []byte {
	n := pad8(len(b))
	if n == len(b) {
		return b
	}
	out := make([]byte, n)
	copy(out, b)
	return out
}
