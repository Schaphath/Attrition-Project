"""En-têtes de sécurité HTTP ajoutés à toutes les réponses de l'interface.

Ils demandent au navigateur de se protéger lui-même :
  - Content-Security-Policy : seules les ressources servies par l'application sont
    chargées (pas de script venu d'un autre site, même si un attaquant arrivait à en
    injecter l'adresse dans la page) ;
  - X-Frame-Options / frame-ancestors : la page ne peut pas être affichée dans un cadre
    d'un autre site (protection contre le « clickjacking ») ;
  - X-Content-Type-Options : le navigateur ne devine pas le type d'un fichier ;
  - Referrer-Policy : l'adresse de l'interface n'est pas transmise aux autres sites.

Shiny a besoin de scripts et de styles « inline » et d'une connexion WebSocket :
la politique les autorise, mais uniquement depuis l'application elle-même.
"""

CONTENT_SECURITY_POLICY = "; ".join([
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline' 'unsafe-eval'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "connect-src 'self' ws: wss:",
    "frame-ancestors 'none'",
    "form-action 'self'",
    "base-uri 'self'",
    "object-src 'none'"
])

SECURITY_HEADERS = [
    (b"content-security-policy", CONTENT_SECURITY_POLICY.encode()),
    (b"x-frame-options", b"DENY"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()")
    ]


class SecurityHeadersMiddleware:
    """Middleware ASGI minimal : ajoute les en-têtes au début de chaque réponse HTTP."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            # Les WebSockets de Shiny passent sans modification
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                existing = {name.lower() for name, _ in message.get("headers", [])}
                message["headers"] = list(message.get("headers", [])) + [
                    (name, value) for name, value in SECURITY_HEADERS if name not in existing
                ]
            await send(message)

        await self.app(scope, receive, send_with_headers)
