package site

import (
	"bytes"
	"html/template"
	"os"
)

// stylesheet is the small inline stylesheet every page carries. It is plain CSS,
// no framework, so a page renders the same on any static host with no external
// fetch. The .disq class greys out and strikes through a disqualified row.
const stylesheet = `
body { font-family: sans-serif; margin: 2rem; color: #222; max-width: 1000px; }
h1, h2 { font-weight: 600; }
a { color: #2563eb; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
th, td { border: 1px solid #ddd; padding: 6px 10px; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { background: #f4f4f4; cursor: pointer; }
tr.disq td { color: #999; text-decoration: line-through; }
sup.ast { color: #b45309; font-weight: 700; }
.badge { display: inline-block; background: #eef; color: #224; border-radius: 4px; padding: 1px 6px; margin-left: 4px; font-size: 11px; text-decoration: none; }
.plots img { max-width: 100%; border: 1px solid #eee; margin: 0.5rem 0; }
.legend { background: #fff8e1; border: 1px solid #f0d98c; padding: 0.5rem 1rem; margin: 1rem 0; }
.legend code { background: #faf3d0; padding: 0 3px; }
.repro { font-family: monospace; font-size: 12px; color: #555; }
.matrix td { text-align: center; }
nav { margin-bottom: 1rem; font-size: 14px; }
`

// pageHead is the shared document head, included by every page template so the
// stylesheet and meta tags appear once.
const headTmpl = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{.Title}}</title>
<style>` + stylesheet + `</style>
</head>
<body>
`

// sortScript is a tiny dependency-free table sorter wired to the th click
// handler. It is plain JavaScript and works on the rendered table without any
// build step. The default order is the server-rendered ranking; clicking a header
// re-sorts client-side, which never changes the canonical ranking the page ships.
const sortScript = `
<script>
document.querySelectorAll('table.sortable th').forEach(function(th, col){
  th.addEventListener('click', function(){
    var tbody = th.closest('table').tBodies[0];
    var rows = Array.prototype.slice.call(tbody.rows);
    var asc = th.dataset.asc !== 'true';
    th.dataset.asc = asc;
    rows.sort(function(a, b){
      var x = a.cells[col].textContent.trim();
      var y = b.cells[col].textContent.trim();
      var nx = parseFloat(x), ny = parseFloat(y);
      if (!isNaN(nx) && !isNaN(ny)) return asc ? nx - ny : ny - nx;
      return asc ? x.localeCompare(y) : y.localeCompare(x);
    });
    rows.forEach(function(r){ tbody.appendChild(r); });
  });
});
</script>
`

// templates holds every page template, parsed once. html/template autoescapes
// every interpolation, so an engine display string or a flag message carrying
// HTML special characters is rendered as text, never as markup.
var templates = template.Must(template.New("site").Parse(
	`{{define "dataset_workload"}}` + headTmpl + datasetWorkloadBody + sortScript + footer + `{{end}}` +
		`{{define "engine"}}` + headTmpl + engineBody + footer + `{{end}}` +
		`{{define "run"}}` + headTmpl + runBody + footer + `{{end}}` +
		`{{define "index"}}` + headTmpl + indexBody + footer + `{{end}}` +
		`{{define "methodology"}}` + headTmpl + methodologyBody + footer + `{{end}}`,
))

const footer = `
</body>
</html>
`

// datasetWorkloadBody is the per-(dataset, workload) page: the plot references, a
// sortable table of every entry, the info badges and asterisks, and the mandatory
// asterisk legend whenever a flagged entry is shown.
const datasetWorkloadBody = `
<nav><a href="{{.RootRel}}index.html">leaderboard</a> / {{.Dataset}} / {{.Workload}}</nav>
<h1>{{.Dataset}} &middot; {{.Workload}}</h1>
<p>Ranked by QPS at recall@k &ge; {{printf "%.2f" .Floor}}, descending. Ties broken by engine id.</p>

<div class="plots">
{{range .Plots}}<figure><figcaption>{{.Title}}</figcaption><img src="{{.File}}" alt="{{.Title}}"></figure>
{{end}}</div>

<table class="sortable">
<thead><tr>
<th>engine</th><th>QPS@floor</th><th>recall</th><th>p50 ms</th><th>p99 ms</th><th>build s</th><th>index MB</th><th>run</th><th>lockfile</th>
</tr></thead>
<tbody>
{{range .Rows}}<tr{{if .Disqualified}} class="disq"{{end}}>
<td>{{.EngineDisplay}}{{if .Asterisk}}<sup class="ast">{{.Asterisk}}</sup>{{end}}{{range .Badges}} <span class="badge">{{.}}</span>{{end}}</td>
<td>{{.RankQPS}}</td>
<td>{{printf "%.4f" .BestRecall}}</td>
<td>{{printf "%.3f" .P50MS}}</td>
<td>{{printf "%.3f" .P99MS}}</td>
<td>{{printf "%.1f" .BuildTimeS}}</td>
<td>{{printf "%.1f" .IndexMB}}</td>
<td><a href="{{.RunHref}}">{{.PlanLabel}}</a></td>
<td title="{{.LockfileDigest}}">{{.LockfileShort}}</td>
</tr>
{{if .ReproduceCmd}}<tr{{if .Disqualified}} class="disq"{{end}}><td colspan="9" class="repro">{{.ReproduceCmd}}</td></tr>
{{end}}{{end}}</tbody>
</table>

{{if or .LegendWarn .LegendDisq}}<div class="legend">
<h2>Asterisk legend</h2>
{{range .LegendWarn}}<p><sup class="ast">{{.Marker}}</sup> {{.Engine}}: <code>{{.Code}}</code> {{.Message}}</p>
{{end}}{{range .LegendDisq}}<p><s>{{.Engine}}</s> disqualified: <code>{{.Code}}</code> {{.Message}}</p>
{{end}}</div>{{end}}
`

// engineBody is the per-engine page: every curve the engine appears on, across
// datasets and workloads, so a reader answers "is this engine good in general or
// only on one dataset".
const engineBody = `
<nav><a href="{{.RootRel}}index.html">leaderboard</a> / engines / {{.EngineID}}</nav>
<h1>{{.EngineDisplay}}</h1>
<p>Every curve this engine appears on.</p>
<table class="sortable">
<thead><tr><th>dataset</th><th>workload</th><th>QPS@{{printf "%.2f" .Floor}}</th><th>best recall</th><th>flags</th><th>page</th></tr></thead>
<tbody>
{{range .Appearances}}<tr{{if .Disqualified}} class="disq"{{end}}>
<td>{{.Dataset}}</td><td>{{.Workload}}</td><td>{{.RankQPS}}</td><td>{{printf "%.4f" .BestRecall}}</td>
<td>{{range .Badges}}<span class="badge">{{.}}</span> {{end}}{{if .Asterisk}}<sup class="ast">{{.Asterisk}}</sup>{{end}}</td>
<td><a href="{{.PageHref}}">open</a></td>
</tr>
{{end}}</tbody>
</table>
`

// runBody is the per-run page: the run identity and a link to its records.jsonl.
const runBody = `
<nav><a href="{{.RootRel}}index.html">leaderboard</a> / runs / {{.RunID}}</nav>
<h1>Run {{.RunID}}</h1>
<table>
<tr><th>started</th><td>{{.StartedAt}}</td></tr>
<tr><th>finished</th><td>{{.FinishedAt}}</td></tr>
<tr><th>vectorbench</th><td>{{.VectorbenchVersion}} ({{.VectorbenchSHA}})</td></tr>
<tr><th>plan</th><td>{{.PlanLabel}}</td></tr>
<tr><th>lockfile</th><td title="{{.LockfileDigest}}">{{.LockfileShort}}</td></tr>
<tr><th>records</th><td><a href="{{.RecordsHref}}">{{.RecordsRef}}</a> ({{.RecordCount}} records, {{.FailureCount}} failures)</td></tr>
</table>
`

// indexBody is the landing page: a dataset-by-workload matrix linking into every
// page, plus links to the engine pages and the methodology.
const indexBody = `
<h1>vectorbench leaderboard</h1>
<p>The recall-vs-QPS Pareto curve is the atomic unit of measurement. Pick a dataset and workload.</p>
<h2>Datasets and workloads</h2>
<table class="matrix">
<thead><tr><th>dataset</th>{{range .Workloads}}<th>{{.}}</th>{{end}}</tr></thead>
<tbody>
{{range .Datasets}}<tr><td>{{.Name}}</td>{{range .Cells}}<td>{{if .Present}}<a href="{{.Href}}">{{.EngineCount}}</a>{{else}}-{{end}}</td>{{end}}</tr>
{{end}}</tbody>
</table>
<h2>Engines</h2>
<ul>{{range .Engines}}<li><a href="{{.Href}}">{{.Display}}</a></li>
{{end}}</ul>
<p><a href="methodology.html">Methodology</a> &middot; <a href="data/">Data</a></p>
`

// methodologyBody renders the methodology page, the rules every number on the
// site was produced under, rendered from docs 06 and 07.
const methodologyBody = `
<nav><a href="index.html">leaderboard</a> / methodology</nav>
<h1>Methodology</h1>
<p>Every number on this site is the rendering of a checked-in result file. The same summaries regenerate the same pages, byte for byte.</p>
<h2>The unit of measurement</h2>
<p>The atomic unit is the recall-vs-QPS Pareto curve, not a single number. A QPS figure with no recall attached is meaningless. The leaderboard ranks at a named recall floor.</p>
<h2>Fairness asterisks</h2>
<p>Every caveat is a machine-readable flag rendered in the open. A warn flag adds a superscript asterisk and a legend line. An info flag adds a badge. A disqualify flag strikes the entry through and removes it from the ranking and the frontier, but keeps it on the page so "tried and failed or excluded" stays visible.</p>
<h2>Reproducibility</h2>
<p>Every entry traces to a plan, a lockfile, and an environment block. An entry that cannot be traced to all three is dropped, never shown without lineage.</p>
<h2>No home engine</h2>
<p>The generator has no concept of a home engine. Every engine id is one string among many, sorted by the same rule. Swapping every engine label leaves the ranking byte-identical except for the labels.</p>
`

// renderTemplate executes a named template into the given file with autoescaping.
func renderTemplate(path, name string, data any) error {
	var buf bytes.Buffer
	if err := templates.ExecuteTemplate(&buf, name, data); err != nil {
		return err
	}
	return os.WriteFile(path, buf.Bytes(), 0o644)
}
