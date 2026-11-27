"""Client de l'API d'inférence.

L'interface ne charge jamais le modèle elle-même : elle passe toujours par l'API.
Un seul modèle, un seul endroit où il est vérifié et surveillé.

La clé API reste côté serveur : elle est ajoutée ici, dans le processus Python de
l'interface, et n'est jamais envoyée au navigateur du conseiller.
"""

import httpx
from settings import Settings

# Même limite que l'API : les fichiers plus grands sont envoyés en plusieurs morceaux
API_BATCH_SIZE = 1000


class ApiError(Exception):
    """Erreur à afficher telle quelle au conseiller (message en français, sans détail technique)."""

    def __init__(self, message: str, details: list[dict] | None = None):
        super().__init__(message)
        self.details = details or []


class ApiClient:
    def __init__(self, settings: Settings):
        self._client = httpx.Client(
            base_url=settings.api_url,
            headers={"X-API-Key": settings.api_key},
            # Délai court pour une requête simple, plus long pour un lot de 1 000 clients
            timeout=httpx.Timeout(30.0, connect=5.0),
        )

    def close(self) -> None:
        self._client.close()

    def _post(self, path: str, payload: dict) -> dict:
        try:
            response = self._client.post(path, json=payload)
        except httpx.HTTPError as error:
            raise ApiError("Le service de prédiction est injoignable. Réessayez dans un instant.") from error

        if response.status_code == 200:
            return response.json()
        if response.status_code == 422:
            detail = response.json().get("detail")
            # Erreurs de cohérence (Pandera) : liste lisible préparée par l'API
            if isinstance(detail, dict):
                raise ApiError(detail.get("message", "Données invalides."), detail.get("erreurs", []))
            raise ApiError("Certaines valeurs sont invalides.", [{"probleme": str(d.get("msg"))} for d in detail])
        if response.status_code == 401:
            # Problème de configuration, pas de la faute du conseiller : on reste vague
            raise ApiError("L'interface n'est pas autorisée à utiliser le service de prédiction.")
        raise ApiError("Le service de prédiction a rencontré une erreur.")

    def explain(self, client: dict) -> dict:
        return self._post("/explain", client)

    def predict_batch(self, clients: list[dict], campaign: dict | None = None) -> dict:
        """Score un nombre quelconque de clients, par morceaux de 1 000."""
        predictions, last = [], None
        for start in range(0, len(clients), API_BATCH_SIZE):
            chunk = clients[start:start + API_BATCH_SIZE]
            payload = {"clients": chunk}
            if campaign:
                payload["campaign"] = campaign
            try:
                last = self._post("/predict/batch", payload)
            except ApiError as error:
                # Les numéros de ligne renvoyés par l'API sont relatifs au morceau : on les recale
                for detail in error.details:
                    if detail.get("ligne") is not None:
                        detail["ligne"] += start
                raise
            predictions.extend(last["predictions"])
        return {
            "predictions": predictions,
            "decision_threshold": last["decision_threshold"],
            "model_version": last["model_version"],
        }

    def model_card(self) -> dict:
        try:
            response = self._client.get("/model")
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as error:
            raise ApiError("Impossible de récupérer la fiche du modèle.") from error
