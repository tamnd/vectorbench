package plot

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
)

// itoa renders an int as decimal, used for axis labels like "Recall@10".
func itoa(n int) string { return strconv.Itoa(n) }

// sortBySelectivity orders a selectivity series left to right on the log x-axis.
func sortBySelectivity(pts []Point) {
	sort.SliceStable(pts, func(i, j int) bool { return pts[i].X < pts[j].X })
}

// sortStrings sorts a slice of strings in place, used to make an effort cell
// deterministic.
func sortStrings(s []string) { sort.Strings(s) }

// formatAny renders an arbitrary value with the default Go formatting, the
// fallback for an effort value that is not a known scalar type.
func formatAny(v any) string { return fmt.Sprintf("%v", v) }

// escapeXML escapes the five XML characters so a label or message is safe inside
// SVG text. HTML-escaping the rest is avoided so engine version strings stay
// readable.
func escapeXML(s string) string {
	r := strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", `"`, "&quot;", "'", "&apos;")
	return r.Replace(s)
}
