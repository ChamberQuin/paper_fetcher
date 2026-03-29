from langchain_core.embeddings import Embeddings
from pydantic import SecretStr
import requests

class ArkEmbeddings(Embeddings):
    """Ark Embeddings."""

    def __init__(self, model: str, api_key: SecretStr, base_url: str):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed search docs.

        Args:
            texts: List of text to embed.

        Returns:
            List of embeddings.
        """
        url = f"{self.base_url}"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key.get_secret_value()}",
        }

        embeddings = []
        for text in texts:
            payload = {
                "model": self.model,
                "input": [{"type": "text", "text": text}],
            }
            response = requests.post(url, json=payload, headers=headers, timeout=60)
            response.raise_for_status()
            data = response.json()
            # print(data)
            print(f"prompt tokens: {data['usage']['prompt_tokens']}")
            embeddings.append(data['data']['embedding'])

        return embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed query text.

        Args:
            text: Text to embed.

        Returns:
            Embedding.
        """
        res = self.embed_documents([text])
        if len(res) == 0:
            raise ValueError("Embedding result is empty.")
        return res[0]

