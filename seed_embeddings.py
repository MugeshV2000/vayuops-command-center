import asyncio
import os
import asyncpg
from pgvector.asyncpg import register_vector
from google import genai


DB_URL = os.environ["DB_URL"]

client = genai.Client(vertexai=True, project="vayuops-hackathon", location="us-central1")

async def main():
    conn = await asyncpg.connect(DB_URL)
    await register_vector(conn)
    rows = await conn.fetch("SELECT sop_id, title, content FROM cold_chain_sops")
    for row in rows:
        text = f"{row['sop_id']} - {row['title']}: {row['content']}"
        res = client.models.embed_content(
            model="gemini-embedding-001", config={"output_dimensionality": 768},
            contents=text,
        )
        vec = res.embeddings[0].values
        await conn.execute(
            "UPDATE cold_chain_sops SET embedding = $1 WHERE sop_id = $2",
            vec,
            row["sop_id"],
        )
        print(f"Embedded {row['sop_id']} ({len(vec)} dims)")
    await conn.close()

if __name__ == "__main__":
    asyncio.run(main())
