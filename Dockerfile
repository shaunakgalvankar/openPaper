FROM python:3.11-slim

# LaTeX, to compile the papers.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        texlive-latex-recommended \
        texlive-latex-extra \
        texlive-fonts-recommended \
        texlive-fonts-extra \
        texlive-science \
        texlive-bibtex-extra \
        cm-super \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Models write plotting code that is run here, so do not run as root.
RUN useradd --create-home paper && mkdir -p /app/paper_output && chown paper /app/paper_output
USER paper

ENV PYTHONUNBUFFERED=1 \
    PAPER_OUTPUT_DIR=/app/paper_output

EXPOSE 8501
CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
