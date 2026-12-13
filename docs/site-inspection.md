# PeMS public feed inspection

Inspected on **2026-12-12** using the public page and its linked directories, without a PeMS account.

## Findings

- Landing page: <https://pems.dot.ca.gov/#data-formats> (the page itself is `https://pems.dot.ca.gov/`; the fragment is a browser anchor).
- The page says that during the PeMS upgrade selected district 5-minute aggregate files are available. Its table has columns `District`, `Dataset`, and `Downloads`; each shown district has the literal dataset label `5-minute aggregate` and a `Recent files` link.
- The public `Recent files` link for District 4 resolves to <https://pems.dot.ca.gov/feeds/D4/Data/5min/>. The public listing is an Apache-style directory index with `Name`, `Last modified`, and `Size` columns and timestamped files such as `5minagg_20261211220500.txt`, followed by `5minagg_latest.txt`.
- The timestamped TXT link pattern and D4 parent directory jointly classify the files as the 5-minute aggregate dataset. The crawler additionally requires that the landing-page row labels the dataset `5-minute aggregate`; it ignores `latest` aliases to avoid repeatedly downloading a changing URL.
- The public D3 `Latest TXT` link returns text data without a login. Its visible content begins with an interval timestamp (`MM/DD/YYYY HH:MM:SS`) followed by comma-separated station records. The page documents the 5-minute station-level and per-lane fields. A timestamped D4 file link was present in the directory listing; the browser inspection tool could not open that individual link, so its individual response headers were not independently recorded.
- The landing page and directory listing are HTML and static in the inspected response; browser automation is not needed. The data download is streamed via standard-library HTTP, and the crawler rejects HTML, empty, or unrecognized content.
- The page showed districts 3, 4, 5, 6, 7, 8, 10, 11, and 12. The project default is District 4 because the repository is built around PEMS04. Other displayed districts can be selected explicitly.

## Verified links

- Landing page: <https://pems.dot.ca.gov/>
- D3 recent listing: <https://pems.dot.ca.gov/feeds/D3/Data/5min/>
- D4 recent listing: <https://pems.dot.ca.gov/feeds/D4/Data/5min/>
- D4 latest file: <https://pems.dot.ca.gov/feeds/D4/Data/5min/5minagg_latest.txt>

## Limits

This inspection establishes that the linked listing and latest text feed are public. The crawler uses only links found in the live landing-page table and each selected district's Recent files listing. If those labels or paths change, it fails the cycle instead of treating the feed as empty. This implementation does not sign in, bypass access controls, or fetch the `latest` alias.
