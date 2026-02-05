Use Python 3.12 or maybe 3.13, latest 3.14 versions wont work

# Python Folder

Be sure to add an .env file to the Python/ folder, it should contain the value DATABASE_URL, which is the connection to the postgres vector db. (I used pgvector with docker)

pip install requirements.txt

db.py and models.py initialize and format the connection to the postgrest vector db.

rag.py contains the basic rag implementation.

main.py brings everything together. Place the PDFs you wish to chunk and embed in the data/ folder, uncomment "# await add_pdf_chunks_to_db(path)" in main.py, then run main.py -> "python3 main.py" (on mac).

This will ingest the pdfs, chunk them, and embed them into the postgres vector datababase.

# TS Folder

The TS folder is just a connection to drizzle studio inorder to view data in the postgres db

run npm i, then run npx drizzle-kit studio to open the drizzle studio web visualizer

