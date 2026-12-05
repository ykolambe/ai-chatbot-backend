# AI Chatbot Backend

A small FastAPI service that sends a chat message to Mistral 7B Instruct on Amazon Bedrock and writes the reply back as a plain-text stream.

The repository also contains `scrapper.py`, a separate command-line script that scrapes a web page, reads a PDF, embeds the text, and answers questions from an in-memory FAISS index. The API does not import that script.

## Architecture

`main.py` exposes the HTTP API. `bedrock.py` owns the Bedrock call. A request takes this path:

```mermaid
sequenceDiagram
    participant Client
    participant FastAPI as FastAPI (main.py)
    participant Bedrock as Amazon Bedrock (bedrock.py)
    Client->>FastAPI: POST /chat {"message": "..."}
    FastAPI->>Bedrock: InvokeModel
    Bedrock-->>FastAPI: outputs[0].text
    FastAPI-->>Client: text/plain, one character at a time
```

1. `POST /chat` validates a JSON body with a single field, `message`.
2. `stream_response` calls `generate_response` and waits for the full model string.
3. `generate_response` calls `bedrock-runtime` `InvokeModel` in `ap-south-1` with model id `mistral.mistral-7b-instruct-v0:2`.
4. The service reads `outputs[0].text` and returns a `StreamingResponse` of media type `text/plain`.
5. The stream yields one character at a time, pausing 1 millisecond between characters.

The Bedrock request body is the raw user message. The API does not add a system prompt or a chat template.

```json
{
  "prompt": "<the message field>",
  "max_tokens": 200,
  "temperature": 0.7
}
```

The boto3 client is created at import time:

```python
boto3.client("bedrock-runtime", region_name="ap-south-1")
```

Importing the app does not call Bedrock. The model is invoked when `/chat` handles a request.

## API

The only application route is `POST /chat`. FastAPI also serves its default docs at `/docs`, ReDoc at `/redoc`, and the OpenAPI schema at `/openapi.json`.

### `POST /chat`

Request body:

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `message` | string | yes | Sent as the model `prompt` |

Response: `200` with `Content-Type: text/plain`. The body is the model text, delivered one character at a time. It is not JSON.

curl:

```bash
curl -N -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain retrieval-augmented generation in two sentences."}'
```

`-N` disables curl's buffer so the character stream shows up as it is written.

Python (stdlib only):

```python
import json
import urllib.request

request = urllib.request.Request(
    "http://127.0.0.1:8000/chat",
    data=json.dumps({"message": "Hello"}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(request) as response:
    print(response.read().decode())
```

### Validation and errors

- A missing `message`, or a `message` that is not a string, is rejected by FastAPI with `422` before Bedrock is called.
- An empty string is a valid `message` and is forwarded to the model.
- If Bedrock returns no `outputs[0].text`, the stream body is `Error: No text found in response.`
- If `InvokeModel` raises, the exception is caught and the stream body is `Error: ` followed by the exception text. That response is still HTTP 200, because the handler returns the error string as the model output.

There is no authentication, rate limit, or CORS middleware on the route.

## Repository layout

| File | Role |
| --- | --- |
| `main.py` | FastAPI app, `ChatRequest`, and the `/chat` stream |
| `bedrock.py` | Bedrock client and `generate_response` |
| `scrapper.py` | Standalone scrape / embed / answer script |
| `requirements.txt` | Third-party packages imported by those files, plus `uvicorn` |
| `LICENSE` | MIT license |

## Standalone scraper

`scrapper.py` runs only when executed as a script (`python scrapper.py`). It is not mounted on the API.

When run, it:

1. Sets `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` to the literal placeholder `KEY`, and `AWS_REGION` to `ap-south-1`. See the credentials section below.
2. Scrapes `https://www.siz.ae` with headless Chrome. ChromeDriver is expected at `/usr/local/bin/chromedriver`. Paragraph text is extracted with BeautifulSoup.
3. Reads a PDF from the hardcoded path `/Users/apple/Work/CustBot/docs/LENDERS_TERMS_AND_CONDITIONS.pdf` with PyMuPDF.
4. Embeds each document with Bedrock model `cohere.embed-multilingual-v3` (`input_type` `search_document`, text truncated to 2048 characters) and stores the vectors in an in-memory `faiss.IndexFlatL2` index.
5. Prompts on stdin until the user types `exit`. Each question is embedded with `input_type` `search_query`, the top 3 chunks are retrieved, and Mistral 7B Instruct (`max_tokens` 300) answers from that context. The reply is printed with a 20 millisecond delay per character.

The FAISS index stays in memory for the life of the process. `POST /chat` does not read it.

## Setup

### Python

Python 3.9 or newer. From the repository root:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `venv\Scripts\activate`.

`requirements.txt` lists the API packages (`fastapi`, `uvicorn`, `boto3`, `pydantic`, `starlette`) and the scraper's packages (`faiss-cpu`, `numpy`, `PyMuPDF`, `selenium`, `beautifulsoup4`). Package versions are unpinned. `venv/` is gitignored.

### AWS credentials

Supply credentials through the standard AWS credential chain. Do not hardcode them, and do not commit them.

`bedrock.py` does not set access keys. boto3 resolves credentials in the usual order: environment variables, the shared credentials file (`~/.aws/credentials` and `~/.aws/config`), then an IAM role when the process runs on AWS. Typical environment variables are `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and, for temporary credentials, `AWS_SESSION_TOKEN`.

The API client always uses region `ap-south-1`. It does not read `AWS_DEFAULT_REGION` or `AWS_REGION`. The IAM principal needs `bedrock:InvokeModel` on `mistral.mistral-7b-instruct-v0:2` in that region, and the model must be enabled in the account.

`.env` is gitignored. This service does not load a `.env` file by itself; export the variables in the shell or rely on the shared credentials file.

`scrapper.py` is the exception. `get_bedrock_client` assigns the placeholder strings `KEY` / `KEY` to `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` before it creates a client. Those assignments override the credential chain for that process. They are not real keys. Remove those three `os.environ` lines before running the script, then use the same credential chain as the API.

### Bedrock model access

In `ap-south-1`, the account needs access to:

- `mistral.mistral-7b-instruct-v0:2` for `POST /chat` and for the scraper's answers
- `cohere.embed-multilingual-v3` only if you run `scrapper.py`

## Run locally

From the repository root, with the virtual environment activated and credentials available:

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/docs` or send the curl request above.

To run the scraper after removing its placeholder credential assignments, updating the PDF path, and installing ChromeDriver at `/usr/local/bin/chromedriver`:

```bash
python scrapper.py
```

## Next steps

These follow from the current code. None of them are implemented.

1. Stream tokens from Bedrock. `generate_response` uses `InvokeModel`, buffers the full string, and the handler then sleeps 1 millisecond per character. `InvokeModelWithResponseStream` would forward tokens as the model produces them.
2. Return model failures as HTTP errors. Failures are caught and written into a `200` text body that starts with `Error:`, including the exception text.
3. Move the region and model id out of the source. Both are fixed in `bedrock.py` (`ap-south-1`, `mistral.mistral-7b-instruct-v0:2`).
4. Reject empty messages, and cap the length of `message`, before calling Bedrock.
5. Remove the placeholder credential assignments in `scrapper.py` so that script uses the default credential chain.
6. Treat the scraper as a separate tool or connect it to the API. Retrieval results never reach `/chat`. The Shopify URL, ChromeDriver path, and PDF path are hardcoded, including a local absolute path.
7. Add tests around a mocked `bedrock-runtime` client: a normal `outputs[0].text` reply, the empty-output error string, and a `422` when `message` is missing.
8. Add authentication before exposing `/chat` beyond a local machine. The route currently accepts any caller.

## License

MIT. See [LICENSE](LICENSE).
