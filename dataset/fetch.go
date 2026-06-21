package dataset

import (
	"fmt"
	"io"
	"net/http"
	"strings"
)

// HTTPFetcher fetches http and https mirrors. It is the default production
// fetcher. FTP mirrors (the TEXMEX corpus) are not handled here: an operator
// points --mirror at a local or corporate HTTP mirror, or supplies an
// FTP-capable fetcher, so the core carries no FTP client. See doc 04 section 6.2.
type HTTPFetcher struct {
	Client *http.Client
}

// NewHTTPFetcher returns a fetcher with a sane timeout.
func NewHTTPFetcher() *HTTPFetcher {
	return &HTTPFetcher{Client: &http.Client{Timeout: 0}} // no overall timeout: large files
}

// Fetch streams url into w.
func (h *HTTPFetcher) Fetch(url string, w io.Writer) error {
	if strings.HasPrefix(url, "ftp://") {
		return fmt.Errorf("fetch: ftp mirror %q needs an operator-supplied fetcher or a local --mirror", url)
	}
	client := h.Client
	if client == nil {
		client = &http.Client{}
	}
	resp, err := client.Get(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("fetch %s: http %d", url, resp.StatusCode)
	}
	_, err = io.Copy(w, resp.Body)
	return err
}
