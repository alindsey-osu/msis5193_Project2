"""MSIS 5193 Project 2."""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from importlib.util import find_spec
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import streamlit as st



def need_package(module, package):
    if find_spec(module) is None:
        if find_spec("pip") is not None:
            command = [sys.executable, "-m", "pip", "install"]
        elif shutil.which("uv"):
            command = ["uv", "pip", "install", "--python", sys.executable]
        else:
            raise ValueError(f"Install {package} in the Python environment that runs Streamlit.")
        with st.spinner(f"Installing {package}…"):
            subprocess.run(command + [package], check=True, timeout=300)



def read_document(upload):
    extension = upload.name.lower().split(".")[-1]
    upload.seek(0)
    if extension == "pdf":
        need_package("pdfminer", "pdfminer.six")
        from pdfminer.high_level import extract_text
        text = extract_text(upload)
    elif extension == "docx":
        need_package("docx2txt", "docx2txt")
        import docx2txt
        text = docx2txt.process(upload)
    elif extension in ("html", "htm"):
        need_package("bs4", "beautifulsoup4")
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(upload, "html.parser")
        text = soup.get_text(" ", strip=True)
    elif extension == "txt":
        data = upload.read()
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            text = data.decode("utf-16")
        else:
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = data.decode("cp1252")
    else:
        raise ValueError("Choose a TXT, PDF, DOCX, or HTML file.")
    if not text.strip():
        raise ValueError("This file has no readable text. For a scanned PDF, use a text copy.")

    return re.sub(r"(?<=[a-z])-[ \t]*\r?\n[ \t]*(?=[a-z])", "", text)



def sections(text):
    result = []
    for page, content in enumerate(text.split("\f"), start=1):
        words = content.split()
        for start in range(0, len(words), 560):
            result.append((page, " ".join(words[start:start + 600])))
            if start + 600 >= len(words):
                break
    return result


def answer_question(question, document, ask, provider="Ollama", ask_final=None):
    if ask_final is None:
        ask_final = ask
    if not document:
        return ask_final(question)
    instruction = ("Use only the document to answer the question. If the document "
                   "does not say, say so.\nQuestion: " + question)
    if provider == "Gemini" and len(document) <= 250_000:
        return ask_final(instruction + "\nDocument:\n" + document)
    parts = sections(document)
    if len(parts) == 1:
        return ask_final(instruction + "\nDocument:\n" + parts[0][1])

    notes = []
    for page, excerpt in parts:
        response = ask("Copy the facts from this excerpt that answer the question. "
                       "Use one short sentence. Reply NONE if it contains no answer.\n"
                       f"Question: {question}\nExcerpt:\n{excerpt}").strip()
        if response and response.upper().strip(".") != "NONE":
            notes.append(f"Page {page}: {response}")
    if not notes:
        return "I could not find an answer in the document."
    evidence = "\n".join(notes)
    if len(evidence.split()) > 1400:
        return "Evidence from the document:\n\n" + "\n\n".join(notes)
    return ask_final(instruction + "\nDocument evidence:\n" + evidence)



def matched_term(reply, label, before):
    source = before.removesuffix("’s").removesuffix("'s").rstrip(" ,")
    for line in reply.splitlines():
        term = line.strip(" \t-•*'\"“”").rstrip(".").strip()
        term = re.sub(r"^(?:the (?:full term|abbreviation) (?:is|means)\s+|"
                      + re.escape(label) + r"\s*(?:stands for|means|:|=|[-–—])\s*)", "", term, flags=re.I)
        term = re.sub(r"\s*\(" + re.escape(label) + r"(?:['’]s)?\)\s*$", "", term, flags=re.I)
        term = re.sub(r"^(?:and |the |an |a )+", "", term.strip(" \t.*'\"“”"), flags=re.I)
        if len(term.split()) < 2 or len(term) > 130:
            continue
        words = re.split(r"[-–—]", term)
        pattern = r"[-–—]".join(re.escape(word) for word in words)
        found = re.search(r"(?<!\w)" + pattern + r"$", source, re.I)
        if found:
            return found.group()
    return ""


def abbreviation_index(document, ask, progress=None):
    passages = []
    marker = r"\(\s*([A-Z][A-Za-z0-9.& '/’\-]{0,19})\s*\)|\bi\.e\.,?\s+([A-Z][A-Za-z0-9]{1,19})\b"
    for page, content in enumerate(document.split("\f"), start=1):
        text = " ".join(content.split())
        for match in re.finditer(marker, text):
            label = (match[1] or match[2]).strip().removesuffix("’s").removesuffix("'s")
            if sum(letter.isupper() for letter in label) < 2 or re.match(r"^[A-Z]\. ", label):
                continue
            before = text[max(0, match.start() - 180):match.start()].strip()
            passages.append((page, label, before))

    entries = {}
    total = len(passages)
    for number, (page, label, before) in enumerate(passages, start=1):
        status = f"Passage {number} of {total} · {label} · page {page}"
        if progress:
            progress((number - 1) / total, text=f"{status} · {len(entries)} definitions found")
        clause = re.split(r"[(),;:!?]|\.\s+", before.rstrip(" ,"))[-1]
        phrase = " ".join(clause.split()[-12:])
        prompt = (f'In the phrase "{phrase} ({label})", what does {label} stand for? '
                  'Copy the full term only.')
        try:
            term = matched_term(ask(prompt), label, before)
            if not term:
                retry = (f'In this excerpt, what does "{label}" stand for?\n'
                         f'Excerpt: "...{before} ({label})"\n'
                         'Answer with the full term only. Copy the words from the excerpt.')
                term = matched_term(ask(retry), label, before)
        except Exception as error:
            raise ValueError(f"{status}: Ollama did not finish. {error}") from error
        if term:
            entries.setdefault((label.casefold(), term.casefold()), (label, term, page))
    if progress:
        progress(1.0, text=f"Checked {total} passages · {len(entries)} source-matched definitions")
    return sorted(entries.values())



def ask_gemini(prompt, model, key, on_text=None):
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse",
        headers={"x-goog-api-key": key, "Content-Type": "application/json",
                 "Accept": "text/event-stream"},
        data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8"),
    )
    try:
        response = urlopen(request, timeout=120)
    except HTTPError as error:
        with error:
            if error.code != 429:
                raise ValueError(f"Gemini returned HTTP {error.code}. Check the key, model ID, and quota.") from error
            try:
                details = json.load(error).get("error", {})
            except ValueError:
                details = {}
            message = details.get("message") or "Google reported a rate or quota limit."
            delay = error.headers.get("Retry-After")
            for detail in details.get("details", []):
                if detail.get("retryDelay"):
                    delay = detail["retryDelay"]
            if delay:
                message += f" Google retry guidance: {delay}."
            raise ValueError(f"Gemini HTTP 429 for {model}. {message.replace(key, '[redacted]')} "
                             "Check this model in your project's AI Studio rate limits.") from error

    text = ""
    data = []
    with response:
        for raw_line in response:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].lstrip(" "))
            if line or not data:
                continue
            event = json.loads("\n".join(data))
            data.clear()
            if "error" in event:
                message = event["error"].get("message") or "Gemini interrupted the response."
                raise ValueError(message.replace(key, "[redacted]"))
            choices = event.get("candidates", [])
            if not choices:
                reason = event.get("promptFeedback", {}).get("blockReason")
                if reason:
                    raise ValueError(f"Gemini blocked the request ({reason}).")
                continue
            choice = choices[0]
            parts = choice.get("content", {}).get("parts", [])
            chunk = "".join(p["text"] for p in parts if p.get("text") and not p.get("thought"))
            if chunk:
                text += chunk
                if on_text:
                    on_text(text)
            if choice.get("finishReason"):
                if text.strip():
                    return text
                raise ValueError(f"Gemini returned no answer ({choice['finishReason']}).")
    raise ValueError("The connection closed before Gemini finished the response.")


def ask_ollama(prompt, base_url, indexing):
    base_url = base_url.rstrip("/")
    cloud = base_url == "https://ollama.com"
    options = {"temperature": 0}
    if indexing and not cloud:
        options["num_predict"] = 48
    model = os.getenv("OLLAMA_MODEL") or ("gpt-oss:20b" if cloud else "llama3.2:1b")
    payload = {"model": model, "stream": False,
               "messages": [{"role": "user", "content": prompt}], "options": options}
    request = Request(base_url + "/api/chat",
                      data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    if cloud:
        key = os.getenv("OLLAMA_API_KEY", "").strip()
        if not key:
            raise ValueError("Add OLLAMA_API_KEY in the Streamlit app's Secrets settings.")
        request.add_unredirected_header("Authorization", "Bearer " + key)
    try:
        with urlopen(request, timeout=90 if indexing else 300) as response:
            return json.load(response)["message"]["content"]
    except HTTPError as error:
        with error:
            if cloud and error.code in (401, 403):
                raise ValueError("Ollama Cloud denied access. Check OLLAMA_API_KEY in Streamlit Secrets.") from error
            if error.code == 404:
                raise ValueError(f"Ollama could not find the chat endpoint or model {payload['model']}.") from error
            raise ValueError(f"Ollama returned HTTP {error.code}.") from error
    except URLError as error:
        raise ValueError("Could not reach the Ollama server. Check that Ollama is running "
                         "and that the app can reach its address.") from error


def show_app():
    st.title("Input to AI")
    base_url = os.getenv("OLLAMA_BASE_URL")
    if not base_url and os.getenv("OLLAMA_API_KEY", "").strip():
        base_url = "https://ollama.com"
    ollama_available = bool(base_url)
    if not base_url:
        base_url = "http://localhost:11434"
        try:
            with socket.create_connection(("localhost", 11434), timeout=0.3):
                ollama_available = True
        except OSError:
            pass
    provider = st.selectbox("Model", ["Ollama", "Gemini"], index=0 if ollama_available else 1)
    task = "Ask a question"
    if provider == "Ollama":
        if base_url.rstrip("/") == "https://ollama.com":
            st.caption("Ollama Cloud processes your question and any document text using the app owner's account.")
        if not ollama_available:
            st.info("Ollama needs a running model server. Start Ollama on the computer running "
                    "this app, or set OLLAMA_BASE_URL to a server the hosted app can reach. "
                    "You can also select Gemini and enter your own key.")
            return
        task = st.radio("Task", ["Ask a question", "Build an abbreviation index"])
    else:
        st.caption("Your question and document text are sent to Google using your own API quota.")
        model = st.text_input("Gemini model ID", value=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()
        key = st.text_input("Your Gemini API key", type="password").strip()

    indexing = task == "Build an abbreviation index"
    with st.form("document_form"):
        if not indexing:
            question = st.text_input("Enter your question", max_chars=2000).strip()
        upload = st.file_uploader("Upload an article" if indexing else "Upload a document (optional)",
                                  type=["txt", "pdf", "docx", "html", "htm"])
        submitted = st.form_submit_button("Generate index" if indexing else "Generate answer")
    if not submitted:
        return
    if indexing and upload is None:
        st.warning("Upload an article first.")
        return
    if not indexing and not question:
        st.warning("Enter a question first.")
        return
    if provider == "Gemini" and (not key or not re.fullmatch(r"[A-Za-z0-9._-]+", model)):
        st.warning("Enter your own API key and a valid Gemini model ID.")
        return

    try:
        document = ""
        if upload is not None:
            with st.spinner("Extracting document text…", show_time=True):
                document = read_document(upload)
        if provider == "Ollama":
            def ask(prompt):
                return ask_ollama(prompt, base_url, indexing)
        else:
            def ask(prompt, on_text=None):
                return ask_gemini(prompt, model, key, on_text)

        with st.spinner("Building the abbreviation index…" if indexing else "Generating an answer…",
                        show_time=True):
            if indexing:
                bar = st.progress(0, text="Finding possible definitions in the article…")
                rows = abbreviation_index(document, ask, progress=bar.progress)
                if not rows:
                    st.warning("The model returned no definitions that matched this article. "
                               "Try asking about one abbreviation in the question view.")
                    return
                output = "\n".join(f"- {label}: {term}" for label, term, page in rows)
                st.subheader("Abbreviation index")
                st.markdown(output)
                with st.expander("Source pages"):
                    st.table([{"Abbreviation": label, "Full term": term, "Page": page}
                              for label, term, page in rows])
                name = upload.name.rsplit(".", 1)[0] + "_index.txt"
                st.download_button("Download index", output, file_name=name, on_click="ignore")
            elif provider == "Gemini":
                st.subheader("AI response")
                output = st.empty()

                def ask_final(prompt):
                    return ask(prompt, output.markdown)

                response = answer_question(question, document, ask, provider, ask_final)
                output.markdown(response)
            else:
                response = answer_question(question, document, ask, provider)
                st.subheader("AI response")
                st.write(response)
    except Exception as error:
        st.error(f"Could not finish this request: {error}")


if __name__ == "__main__":
    show_app()

