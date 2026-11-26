# AGENTS.md

## Project Overview

Build a semantic entertainment search and recommendation application for
movies, TV shows, and anime using TMDB as the only external catalog data
source.

Both search and recommendations are served from Qdrant, seeded once
with the top ~1000 titles from TMDB. The user enters a title or a
free-text description in the search bar; results come from Qdrant. If
the searched title is missing, it is fetched from TMDB and added on
demand. The user selects the intended work, views its details, and
receives the top 4 similar titles with similarity scores.

## Confirmed Technical Decisions

-   **Language:** Python
-   **Package manager:** `uv`
-   **AI orchestration:** LangChain
-   **Embedding model:** `intfloat/multilingual-e5-small`
-   **Embedding dimensions:** 384
-   **Vector database:** Qdrant Cloud
-   **Catalog and metadata source:** TMDB API only
-   **UI:** Streamlit
-   **Configuration:** environment variables / Streamlit Secrets
-   **Initial recommendation approach:** vector similarity retrieval; no
    LLM is required for the first version.
-   **Catalog language scope:** English and Arabic titles.
-   **Ingestion scope:** top ~1000 TMDB titles by `popularity.desc`,
    with on-demand additions for titles missing from Qdrant.
-   **Anime:** not a separate classification; anime is represented
    within TMDB TV shows.
-   **Catalog language scope:** English and Arabic titles.
-   **Ingestion scope:** top ~1000 TMDB titles by `popularity.desc`,
    with on-demand additions for titles missing from Qdrant.
-   **Anime:** not a separate classification; anime is represented
    within TMDB TV shows.
-   **Catalog language scope:** English and Arabic titles.
-   **Ingestion scope:** top ~1000 TMDB titles by `popularity.desc`,
    with on-demand additions for titles missing from Qdrant.
-   **Anime:** not a separate classification; anime is represented
    within TMDB TV shows.
-   **Catalog language scope:** English and Arabic titles.
-   **Ingestion scope:** top ~1000 TMDB titles by `popularity.desc`,
    with on-demand additions for titles missing from Qdrant.
-   **Anime:** not a separate classification; anime is represented
    within TMDB TV shows.

Do not add Jikan, another catalog provider, PostgreSQL, or another
vector database unless the project owner explicitly changes the
requirements.

## Product Requirements

1.  Serve search results from Qdrant, seeded with the top ~1000 TMDB
    titles, by name or by a free-text description.
2.  Display the selected title's metadata and poster where available.
3.  Retrieve semantically similar titles from Qdrant.
4.  Return the top 4 recommendations, excluding the selected title.
5.  Show a similarity score for each recommendation. A textual
    explanation is not required in the current version.
6.  Support movies and TV shows, including anime represented within
    TMDB TV shows.
7.  Handle missing metadata, duplicate records, unavailable posters, and
    API failures gracefully.
8.  When a searched title is not present in Qdrant, fetch it from TMDB
    and add it on demand.

## Architecture

### Data ingestion (offline / scheduled)

`TMDB API -> normalization and validation -> text construction -> multilingual-e5-small -> Qdrant`

-   Fetch catalog records from TMDB using its discover and detail
    endpoints.
-   Store TMDB identifiers and media type so movie and TV identifiers
    cannot collide.
-   Normalize titles, dates, genres, language, overview, and image
    paths.
-   Construct a consistent text representation for each title.
-   Generate embeddings using the selected model.
-   Upsert vectors and metadata into Qdrant.
-   Make ingestion repeatable and idempotent; rerunning it must update
    existing points rather than create duplicates.

### User search and recommendations (online)

`Streamlit -> Qdrant search -> title selection -> Qdrant retrieval -> ranking -> top 4`

-   Serve both search and recommendation retrieval from Qdrant; TMDB is
    used only for seeding the catalog and on-demand additions.
-   Resolve the user's query (name or description) by embedding it with
    the `query:` prefix and searching Qdrant.
-   If no matching title is found, fetch it from TMDB, embed it with the
    `passage:` prefix, and add it before showing results.
-   Once a title is selected, use its stored vector to query Qdrant.
-   Exclude the source title by its stable identifier and media type.
-   Retrieve more candidates than needed, then apply filtering and
    ranking before returning 4.

## Qdrant Collection and Payload

Create one collection initially, for example `entertainment_titles`,
using 384-dimensional vectors and a distance metric suitable for cosine
similarity.

Each point should contain a payload similar to:

``` json
{
  "tmdb_id": 123,
  "media_type": "movie",
  "title": "Example title",
  "original_title": "Original title",
  "overview": "Plot summary...",
  "genres": ["Science Fiction", "Drama"],
  "release_date": "2024-01-01",
  "vote_average": 7.8,
  "vote_count": 1200,
  "original_language": "en",
  "poster_path": "/example.jpg",
  "embedding_text_version": 1
}
```

Requirements: - Use a stable point identity derived from both
`media_type` and `tmdb_id`, because movie and TV identifiers are
separate namespaces. - Store useful metadata in the Qdrant payload; do
not store poster image files in Qdrant. - Create payload indexes for
fields used in filters, such as `media_type`, `original_language`, and
genre if filtering by them is implemented. - Keep the embedding input
text separate from display metadata. - Confirm the Qdrant collection
vector size is 384 before ingestion. - Keep credentials out of source
control.

## Embedding Rules

-   Use the exact model `intfloat/multilingual-e5-small`.
-   Use the model's expected prefixes consistently:
    -   Documents: `passage: ...`
    -   Search queries: `query: ...`
-   Use the same text construction rules for initial ingestion and
    future updates.
-   Build embedding text from useful semantic fields, for example title,
    genres, overview, and relevant keywords when available.
-   Do not include volatile values such as popularity, vote count, or
    rating in the semantic text by default; keep these as payload
    metadata for optional ranking.
-   Handle empty or very short overviews without producing malformed
    input.
-   Version the text-construction logic so records can be re-embedded
    when it changes.
-   Do not interpret cosine similarity as the probability that a user
    will like a title. Label it as a similarity score.

## TMDB Data Collection

-   Use TMDB as the only catalog source.
-   Respect TMDB API rate limits, terms, and attribution requirements.
-   Use pagination and bounded ingestion batches.
-   Seed the initial catalog with the top ~1000 titles via discover
    endpoints.
-   Use search endpoints only for on-demand additions of titles missing
    from Qdrant.
-   Fetch detail records only when needed.
-   Store the TMDB media type (`movie` or `tv`) explicitly.
-   Limit the catalog to English and Arabic titles.
-   Anime is not a separate classification; anime titles are covered as
    TMDB TV shows. Do not add a dedicated anime label or filter.
-   Do not assume all TMDB titles are available in every language or
    have complete metadata.

## Recommendation Logic

Initial version: 1. Resolve the selected title from Qdrant. 2. Obtain
its canonical embedding. 3. Query Qdrant for nearest neighbors. 4. Exclude the
selected title. 5. Apply any confirmed media-type, language, or anime
filters. 6. Optionally use vote count / rating as a secondary quality
signal, without allowing popularity to dominate semantic relevance. 7.
Return the top 4.

The current version does not generate textual explanations; it reports
a similarity score per recommendation. Do not claim that a
recommendation is personalized to the user's taste; the initial system
is content-based, not collaborative filtering.

## Suggested Repository Structure

``` text
project/
├── app.py
├── config.py
├── database.py
├── pyproject.toml
├── .env.example
├── .gitignore
├── services/
│   ├── tmdb.py
│   ├── embeddings.py
│   ├── search.py
│   └── recommendations.py
├── pipelines/
│   ├── ingestion.py
│   └── text_builder.py
├── tests/
│   ├── test_text_builder.py
│   ├── test_embeddings.py
│   ├── test_ingestion.py
│   └── test_recommendations.py
└── README.md
```

Keep modules focused. Avoid putting TMDB requests, embedding logic,
Qdrant operations, recommendation ranking, and Streamlit UI code in one
file.

## Environment Configuration

Use environment variables locally and Streamlit Secrets in deployment.

Example `.env.example`:

``` env
TMDB_API_KEY=
QDRANT_URL=
QDRANT_API_KEY=
QDRANT_COLLECTION=entertainment_titles
```

-   Never commit `.env` or real API keys.
-   Validate required configuration at startup and provide actionable
    error messages.
-   Use a single shared Qdrant client rather than creating a new client
    for every request.

## Implementation Milestones

### Milestone 1 --- Project setup

-   Initialize the project with `uv`.
-   Add required dependencies.
-   Create the repository structure.
-   Configure environment variables.
-   Verify TMDB and Qdrant connectivity.

**Done when:** the app can successfully call TMDB and connect to the
intended Qdrant Cloud cluster.

### Milestone 2 --- Embedding validation

-   Load `intfloat/multilingual-e5-small`.
-   Verify output dimension is 384.
-   Define and test canonical document text construction.
-   Verify document and query prefixes are applied correctly.
-   Run a small semantic retrieval experiment.

**Done when:** embeddings are consistent and Qdrant accepts a test
vector in the configured collection.

### Milestone 3 --- Qdrant schema

-   Create the collection with the correct vector size and distance
    metric.
-   Define stable point IDs.
-   Define the payload schema and required indexes.
-   Test upsert, retrieval, filtering, and deletion on test records.

**Done when:** test records can be inserted, retrieved, filtered, and
updated without duplicates.

### Milestone 4 --- TMDB ingestion pipeline

-   Seed Qdrant with the top ~1000 TMDB titles (movies and TV) by
    `popularity.desc`, limited to English and Arabic titles.
-   Implement paginated catalog fetching.
-   Normalize movie and TV records.
-   Build embedding text.
-   Generate vectors in batches.
-   Upsert vectors and payloads.
-   Add retry handling, logging, and checkpointing.
-   Support incremental updates.

**Done when:** a bounded dataset can be ingested repeatedly without
duplicate points or data loss.

### Milestone 5 --- Search and title resolution

-   Implement Qdrant search by name or free-text description.
-   Fetch and add a title from TMDB on demand when it is missing.
-   Let the user select the correct result when titles are ambiguous.
-   Display the selected title's metadata.
-   Handle empty results and API errors.

**Done when:** users can reliably find and select a movie or TV title
from Qdrant, with missing titles added on demand.

### Milestone 6 --- Recommendation engine

-   Retrieve similar vectors from Qdrant.
-   Exclude the source title.
-   Implement confirmed filters and optional secondary ranking.
-   Return the top 4 results with similarity scores.
-   Test recommendations across different genres and media types.

**Done when:** recommendations are relevant, the source title is
excluded, and each result shows a similarity score.

### Milestone 7 --- Streamlit interface

-   Build the search experience.
-   Display selected-title details.
-   Display four recommendation cards.
-   Show similarity scores with clear labeling.
-   Add loading, empty, and error states.
-   Keep secrets and backend logic out of the UI layer where practical.

**Done when:** the complete user flow works from search to
recommendations.

### Milestone 8 --- Evaluation and deployment

-   Create a small manually reviewed evaluation set.
-   Measure relevance at top 4 and inspect failure cases.
-   Test latency and API usage.
-   Deploy the Streamlit app.
-   Configure Streamlit Secrets.
-   Verify the deployed app connects securely to Qdrant Cloud.
-   Document setup, ingestion, and deployment.

**Done when:** the deployed application works end-to-end and can be
maintained reproducibly.

## Resolved Decisions

-   Catalog language scope: English and Arabic titles.
-   Ingestion scope: top ~1000 TMDB titles by `popularity.desc`, seeded
    once, with on-demand additions for titles missing from Qdrant.
-   Anime classification: none; anime is represented within TMDB TV
    shows, with no dedicated label or filter.

Ask for these decisions before implementing corresponding filters or
making claims about catalog coverage.

## Engineering Standards

-   Prefer clear, testable functions and type hints.
-   Keep API clients and credentials in configuration/service modules.
-   Add timeouts, retries with backoff, and useful error logging for
    external calls.
-   Batch embedding and Qdrant operations where practical.
-   Make ingestion resumable and idempotent.
-   Avoid unnecessary LLM calls and avoid adding infrastructure before
    it is justified.
-   Add tests for data normalization, stable IDs, embedding text,
    ingestion, and recommendation filtering.
-   Never expose secrets in logs, UI, exceptions, or committed files.
-   Document any change to the schema, embedding model, vector
    dimensions, or text-construction version.

## Working Instructions for Coding Agents

1.  Read this file before making project changes.
2.  Inspect the existing repository before creating or modifying files.
3.  Preserve the confirmed technology choices and product requirements.
4.  Do not silently change the embedding model, vector dimensions, data
    source, or database.
5.  Implement one milestone at a time; run relevant tests before moving
    on.
6.  If an open decision blocks implementation, ask the project owner
    rather than inventing a requirement.
7.  Report files changed, commands run, test results, and any remaining
    blockers at the end of each milestone.
