# GTNH Wiki structured snapshot

This directory's parent contains a local index built from the public GTNH
Wikis. The snapshot is for exact retrieval and verifiable block counts in the
QQ bot; it is not a replacement for the source pages.

## Access policy checked on 2026-12-04

- English Wiki: `https://wiki.gtnewhorizons.com/robots.txt`
  - Allows `/w/api.php?action=mobileview`.
  - Disallows general `/w/` paths and `action=` query crawling.
  - The sitemap is advertised at `https://wiki.gtnewhorizons.com/sitemap.xml`.
- Chinese Wiki: `https://gtnh.huijiwiki.com/robots.txt`
  - Disallows `action=` query crawling, including the MediaWiki query API.
  - Disallows Template, User, Data, Html and Special namespaces.
  - Only public article pages inside the allowed namespaces should be used.
- Cloudflare may require a normal browser visit. Complete that challenge in the
  visible browser if needed; do not script around or bypass it.

The existing snapshots were produced from validated browser sessions. A future
refresh should use the allowed rendered article route and should re-check
robots first. The live MediaWiki 1.46 installation currently rejects
`action=mobileview` with `badvalue`, so the article URL is the usable fallback.

Category pages are a practical discovery route:

- English `Category:Multiblocks`: 228 links, all present in the snapshot.
- Chinese `Category:多方块结构`: 337 unique links; the only apparent missing
  link redirects to an existing article.

## Current coverage

- English snapshot: 992 main-namespace pages.
- Chinese snapshot: 5,751 pages, including redirect pages.
- Structured entities: 3,320.
- Multiblocks: 586 (367 Chinese + 219 English).
- Block component records: 4,955.
- Alias records: 8,123; 7,432 normalized spellings; 45 ambiguous spellings.
- Block dictionary after merging localization and Wiki structure components:
  7,626 block/machine/hatch/bus names.
- Block aliases: 14,278 English/Chinese name records.
- Wiki-only structure components added beyond localization: 974.
- Combined Wiki and block alias records: 22,401; 19,920 unique normalized
  spellings after removing 1,221 overlapping alias keys.

The multiblock catalog contains 567 pages with machine-readable component rows.
The remaining pages describe structures only in prose, tables, or images. The
raw wikitext remains available in the two snapshot JSONL files for those cases.

## Block count semantics

Each multiblock record contains `components`. Every component stores:

- `minimum` and `maximum`;
- `unbounded` (`1+`, `0+`, etc.);
- `quantity_raw` and `note`;
- `functional` for buses, hatches and interfaces.

`minimum_total_blocks` and `maximum_finite_total_blocks` aggregate the rows on
that page. They are deliberately labeled as aggregates because a page may list
alternative tiers, optional modules, or expansions that cannot coexist. Prefer
the per-component quantity when stating a specific build. `maximum` is null
when at least one row is unbounded.

## Outputs

- `knowledge/gtnh_wiki_entities.jsonl`: normalized metadata for every recognized
  item, material, entity, dimension, quest, study, achievement, version and
  multiblock template.
- `knowledge/gtnh_wiki_multiblocks.jsonl`: full block component structure.
- `knowledge/gtnh_wiki_multiblocks.csv`: review-friendly multiblock summary.
- `knowledge/gtnh_wiki_aliases.jsonl`: canonical titles, nicknames,
  abbreviations, English names, English Wiki titles and redirects.
- `knowledge/gtnh_wiki_aliases.csv`: review-friendly alias index.
- `knowledge/gtnh_wiki_catalog_manifest.json`: counts, source paths, licenses and
  SHA-256 hashes.
- `knowledge/gtnh_block_dictionary.jsonl`: bilingual block, machine, casing,
  frame, hatch and bus names, including Wiki-only structure components.
- `knowledge/gtnh_block_aliases.jsonl`: one row per English/Chinese block-name
  alias, with Wiki entity links when an exact normalized name matches.
- `knowledge/gtnh_block_dictionary.csv`: review-friendly block dictionary.
- `knowledge/gtnh_block_dictionary_manifest.json`: counts and hashes for the
  localization dictionary.
- `knowledge/wiki_multiblock_category_index.json`: rendered category-page link
  discovery results used to check snapshot coverage.

Rebuild the structured catalog after refreshing the snapshots:

```powershell
python scripts\extract_wiki_catalog.py `
  --snapshots knowledge\wiki_zh_snapshot.jsonl knowledge\wiki_snapshot.jsonl `
  --output-dir knowledge

python scripts\extract_localization_blocks.py
```

## Attribution

- English Wiki content is published under CC BY-SA 4.0 unless otherwise noted.
- Chinese-original Wiki content is published under CC BY-NC-SA 3.0.
- Chinese pages adapted from the English Wiki follow CC BY-SA 3.0.
- Chinese pages adapted from MCMOD follow CC BY-NC-SA 3.0.

Preserve the page URL and `updated` timestamp in derived records. Re-check the
source page when a license footer or version notice marks an exception.
