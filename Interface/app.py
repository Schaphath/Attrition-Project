"""Interface web des conseillers clientèle (Shiny for Python).

Pages :
    1. Nouveau client     : formulaire, score de risque, facteurs explicatifs, actions conseillées
    2. Fichier clients    : import d'un CSV, score de chaque client, bilan de campagne, export
    3. Historique         : prédictions passées, filtres, saisie du retour terrain (parti / resté)
    4. Simulateur         : rentabilité d'une campagne de rétention selon ses hypothèses
    5. Comprendre le modèle : performances, variables importantes, équité

Lancer en local (avec la base et l'API démarrées, voir le README) :
    uvicorn app:app --app-dir Interface --port 8501
"""

import functools
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # rendu des graphiques sans fenêtre, côté serveur

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from api_client import ApiClient, ApiError
from auth import User, login, register
from csv_import import CsvError, read_clients_csv, template_csv, to_csv_bytes
from db import Database, DatabaseUnavailable
from labels import CHOICES, FIELD_LABELS, OUTCOME_LABELS, RISK_LABELS, translate
from security import SecurityHeadersMiddleware
from settings import get_settings
from shiny import App, Inputs, Outputs, Session, reactive, render, ui

from attrition import business
from attrition.schema import INTERNET_OPTIONS, MODEL_INPUT_COLUMNS, NUMERIC_BOUNDS

WWW_DIR = Path(__file__).resolve().parent / "www"
BLUE, ORANGE, GREEN, RED, GREY = "#2563EB", "#F97316", "#16A34A", "#DC2626", "#94A3B8"
RISK_COLORS = {"faible": GREEN, "modéré": ORANGE, "élevé": RED}
GROUP_LABELS = {"Female": "Femmes", "Male": "Hommes", "0": "Non seniors", "1": "Seniors"}

DB_DOWN_MESSAGE = "La base de données est momentanément injoignable. Réessayez dans un instant."

settings = get_settings()
database = Database(settings)
api = ApiClient(settings)


# ==========================================================================
#  Petits composants d'affichage
# ==========================================================================
def select(field: str, selected: str | None = None):
    return ui.input_select(field, FIELD_LABELS[field], choices=CHOICES[field], selected=selected)


def gauge(probability: float, threshold: float, level: str):
    """Jauge horizontale : remplissage = risque, trait vertical = seuil de décision."""
    return ui.div(
        ui.div(
            ui.div(class_="gauge-fill", style=f"width:{probability * 100:.1f}%;background:{RISK_COLORS[level]}"),
            ui.div(class_="gauge-threshold", style=f"left:{threshold * 100:.1f}%", title="Seuil de décision"),
            class_="gauge",
        ),
        ui.div(
            ui.span("0 %"), ui.span(f"seuil {threshold:.0%}", style=f"margin-left:{threshold * 100 - 6:.0f}%"),
            ui.span("100 %", style="margin-left:auto"),
            class_="gauge-scale",
        ),
    )


def factor_bars(factors: list[dict]):
    """Barres horizontales des facteurs : rouge si le facteur augmente le risque, vert sinon."""
    largest = max((abs(f["impact"]) for f in factors), default=1) or 1
    rows = []
    for f in factors:
        width = abs(f["impact"]) / largest * 100
        color = RED if f["impact"] > 0 else GREEN
        rows.append(ui.div(
            ui.div(ui.strong(f["label"]), ui.span(f" : {translate(f['variable'], f['value'])}"),
                   class_="factor-label"),
            ui.div(ui.div(class_="factor-bar", style=f"width:{width:.0f}%;background:{color}"), class_="factor-track"),
            ui.div(f["direction"], class_="factor-direction", style=f"color:{color}"),
            class_="factor-row",
        ))
    return ui.div(*rows)


def db_safe(handler):
    """Si la base ne répond pas, on prévient le conseiller au lieu de faire planter sa session."""

    @functools.wraps(handler)
    def wrapper(*args, **kwargs):
        try:
            return handler(*args, **kwargs)
        except DatabaseUnavailable:
            ui.notification_show(DB_DOWN_MESSAGE, type="error", duration=8)
            return None

    return wrapper


def tiles(min_width: str, *boxes):
    """Rangée de tuiles qui passe à la ligne toute seule quand l'écran est étroit."""
    return ui.layout_column_wrap(*boxes, width=min_width, fixed_width=False)


def euros(value: float) -> str:
    # Espace insécable : « 1 434 € » ne doit jamais être coupé en fin de ligne
    return f"{value:,.0f} €".replace(",", " ")


def error_table(details: list[dict]):
    rows = [
        ui.tags.tr(
            ui.tags.td("—" if d.get("ligne") is None else str(d["ligne"])),
            ui.tags.td(FIELD_LABELS.get(d.get("colonne"), d.get("colonne") or "ligne entière")),
            ui.tags.td(d.get("probleme", "")),
            ui.tags.td(d.get("valeur") or ""),
        )
        for d in details
    ]
    return ui.tags.table(
        ui.tags.thead(ui.tags.tr(*[ui.tags.th(h) for h in ("Ligne", "Colonne", "Problème", "Valeur")])),
        ui.tags.tbody(*rows),
        class_="table table-sm error-table",
    )


# ==========================================================================
#  Écrans
# ==========================================================================
def login_screen(show_register: bool):
    if show_register:
        form = ui.div(
            ui.h4("Créer un compte conseiller"),
            ui.input_text("reg_full_name", "Nom affiché", placeholder="Ex. : Claire Martin"),
            ui.input_text("reg_username", "Identifiant", placeholder="minuscules, chiffres, . - _"),
            ui.input_password("reg_password", "Mot de passe (12 caractères minimum)"),
            ui.input_password("reg_confirmation", "Confirmer le mot de passe"),
            ui.input_action_button("register_btn", "Créer le compte", class_="btn-primary w-100"),
            ui.input_action_link("show_login", "J'ai déjà un compte", class_="d-block mt-3 text-center"),
        )
    else:
        form = ui.div(
            ui.h4("Connexion"),
            ui.input_text("login_username", "Identifiant", autocomplete="username"),
            ui.input_password("login_password", "Mot de passe"),
            ui.input_action_button("login_btn", "Se connecter", class_="btn-primary w-100"),
            ui.input_action_link("show_register", "Créer un compte", class_="d-block mt-3 text-center")
            if settings.allow_registration else None,
        )
    return ui.div(
        ui.div(
            ui.div(ui.img(src="logo.svg", height="56px"), ui.h2("Attrition"),
                   ui.p("Anticiper les départs, garder les clients.", class_="text-muted"), class_="login-brand"),
            form,
            class_="login-card",
        ),
        class_="login-page",
    )


def client_form():
    return ui.div(
        ui.card(
            ui.card_header("1. Profil du client"),
            ui.input_text("customer_id", "Identifiant client (facultatif)", placeholder="Ex. : CLI-000123"),
            ui.layout_columns(select("gender"), select("SeniorCitizen", "0"), col_widths=[6, 6]),
            ui.layout_columns(select("Partner"), select("Dependents"), col_widths=[6, 6]),
        ),
        ui.card(
            ui.card_header("2. Contrat et facturation"),
            ui.layout_columns(
                ui.input_numeric("tenure", FIELD_LABELS["tenure"], value=2, min=0, max=NUMERIC_BOUNDS["tenure"][1]),
                select("Contract"),
                col_widths=[6, 6],
            ),
            ui.layout_columns(select("PaymentMethod"), select("PaperlessBilling", "Yes"), col_widths=[6, 6]),
            ui.layout_columns(
                ui.input_numeric("MonthlyCharges", FIELD_LABELS["MonthlyCharges"], value=75.5, min=10, max=250,
                                 step=0.5),
                ui.div(
                    ui.input_numeric("TotalCharges", FIELD_LABELS["TotalCharges"], value=151.0, min=0, max=30000),
                    ui.input_action_link("estimate_total", "Estimer : ancienneté × facture"),
                ),
                col_widths=[6, 6],
            ),
        ),
        ui.card(
            ui.card_header("3. Services souscrits"),
            ui.layout_columns(select("PhoneService", "Yes"), select("MultipleLines"), col_widths=[6, 6]),
            select("InternetService", "Fiber optic"),
            ui.layout_columns(*[select(o) for o in INTERNET_OPTIONS], col_widths=[6, 6, 6, 6, 6, 6]),
        ),
        ui.input_action_button("predict_btn", "Évaluer le risque de départ", class_="btn-primary btn-lg w-100"),
    )


def main_screen(user: User):
    return ui.div(
        ui.div(
            ui.div(ui.img(src="logo.svg", height="32px"), ui.strong("Attrition"), class_="brand"),
            ui.div(ui.span(f"Connecté : {user.display_name}"),
                   ui.input_action_button("logout_btn", "Se déconnecter", class_="btn-sm btn-outline-secondary"),
                   class_="user-box"),
            class_="topbar",
        ),
        ui.navset_underline(
            ui.nav_panel(
                "Nouveau client",
                ui.layout_columns(client_form(), ui.output_ui("prediction_result"), col_widths=[7, 5]),
            ),
            ui.nav_panel(
                "Fichier clients",
                ui.layout_sidebar(
                    ui.sidebar(
                        ui.p("Importez un fichier CSV (séparateur « , » ou « ; », 10 000 clients maximum)."),
                        ui.download_button("download_template", "Télécharger le modèle de fichier",
                                           class_="btn-sm btn-outline-primary w-100"),
                        ui.input_file("csv_file", "Fichier clients", accept=[".csv"], multiple=False,
                                      button_label="Parcourir…", placeholder="Aucun fichier"),
                        ui.input_action_button("batch_btn", "Scorer les clients", class_="btn-primary w-100"),
                        width=320,
                    ),
                    ui.output_ui("batch_result"),
                ),
            ),
            ui.nav_panel(
                "Historique",
                ui.output_ui("feedback_stats"),
                ui.card(
                    ui.layout_columns(
                        ui.input_select("filter_risk", "Niveau de risque",
                                        {"": "Tous", **RISK_LABELS}),
                        ui.input_select("filter_outcome", "Issue", {"": "Toutes", **OUTCOME_LABELS}),
                        ui.input_text("filter_search", "Rechercher un client", placeholder="Identifiant…"),
                        col_widths=[3, 3, 6],
                    ),
                    ui.output_data_frame("history_table"),
                    ui.div(
                        ui.span("Pour les lignes sélectionnées :", class_="me-2"),
                        ui.input_action_button("mark_left", "Le client est parti", class_="btn-sm btn-danger"),
                        ui.input_action_button("mark_stayed", "Le client est resté", class_="btn-sm btn-success"),
                        ui.input_action_button("mark_unknown", "Effacer le retour",
                                               class_="btn-sm btn-outline-secondary"),
                        class_="feedback-actions",
                    ),
                ),
            ),
            ui.nav_panel(
                "Simulateur de campagne",
                ui.layout_sidebar(
                    ui.sidebar(
                        ui.p("Hypothèses de la campagne de rétention :"),
                        ui.input_slider("sim_cost", "Coût d'une offre (€ par client contacté)", 0, 200, 70, step=5),
                        ui.input_slider("sim_acceptance", "Taux d'acceptation des futurs partants (%)", 0, 100, 30),
                        ui.input_slider("sim_horizon", "Valeur d'un client sauvé (mois de facture)", 1, 36, 12),
                        ui.p("Base : vos clients dont l'issue n'est pas encore connue (dernière évaluation "
                             "de chaque client).", class_="text-muted small"),
                        width=340,
                    ),
                    ui.output_ui("simulation"),
                ),
            ),
            ui.nav_panel("Comprendre le modèle", ui.output_ui("model_page")),
            id="main_nav",
        ),
        ui.output_ui("footer"),
    )


app_ui = ui.page_fluid(
    ui.head_content(
        ui.tags.title("Attrition · Rétention client"),
        ui.tags.link(rel="icon", href="logo.svg"),
        ui.tags.link(rel="stylesheet", href="style.css"),
        # Entrée dans le champ mot de passe = clic sur « Se connecter »
        ui.tags.script(
            "document.addEventListener('keydown', function (e) {"
            "  if (e.key === 'Enter' && e.target && e.target.id === 'login_password') {"
            "    var b = document.getElementById('login_btn'); if (b) { b.click(); }"
            "  }"
            "});"
        ),
    ),
    ui.output_ui("root"),
    class_="app-container",
)


# ==========================================================================
#  Logique
# ==========================================================================
def server(input: Inputs, output: Outputs, session: Session):
    current_user: reactive.Value[User | None] = reactive.value(None)
    show_register = reactive.value(False)
    last_activity = reactive.value(datetime.now(UTC))
    last_prediction: reactive.Value[dict | None] = reactive.value(None)
    batch_state: reactive.Value[dict | None] = reactive.value(None)
    history_version = reactive.value(0)   # incrémenté pour forcer le rechargement de l'historique

    def touch():
        last_activity.set(datetime.now(UTC))

    # ------------------------------------------------------------------
    #  Connexion, inscription, déconnexion, expiration de session
    # ------------------------------------------------------------------
    @render.ui
    def root():
        user = current_user()
        return main_screen(user) if user else login_screen(show_register())

    @reactive.effect
    @reactive.event(input.login_btn)
    @db_safe
    def _login():
        user, message = login(database, input.login_username() or "", input.login_password() or "")
        if user is None:
            ui.notification_show(message, type="error", duration=6)
            return
        touch()
        current_user.set(user)

    @reactive.effect
    @reactive.event(input.show_register)
    def _show_register():
        if settings.allow_registration:
            show_register.set(True)

    @reactive.effect
    @reactive.event(input.show_login)
    def _show_login():
        show_register.set(False)

    @reactive.effect
    @reactive.event(input.register_btn)
    @db_safe
    def _register():
        # Double contrôle : le bouton n'existe que si l'inscription est ouverte, mais on
        # revérifie côté serveur (un utilisateur averti peut envoyer l'événement à la main).
        if not settings.allow_registration:
            return
        ok, message = register(database, input.reg_username() or "", input.reg_password() or "",
                               input.reg_confirmation() or "", input.reg_full_name() or "")
        ui.notification_show(message, type="message" if ok else "error", duration=6)
        if ok:
            show_register.set(False)

    @reactive.effect
    @reactive.event(input.logout_btn)
    def _logout():
        current_user.set(None)
        last_prediction.set(None)
        batch_state.set(None)

    @reactive.effect
    def _session_timeout():
        # Vérifie chaque minute : sans action pendant N minutes, on déconnecte
        reactive.invalidate_later(60)
        if current_user() is None:
            return
        idle = (datetime.now(UTC) - last_activity()).total_seconds() / 60
        if idle > settings.session_timeout_minutes:
            current_user.set(None)
            ui.notification_show("Session expirée après une période d'inactivité.", type="warning", duration=None)

    @render.ui
    def footer():
        try:
            version = api.model_card().get("model_version", "?")
        except ApiError:
            version = "indisponible"
        return ui.div(
            f"Modèle version {version} · Projet de démonstration : données publiques, "
            "aucune valeur commerciale réelle.",
            class_="footer",
        )

    # ------------------------------------------------------------------
    #  Page 1 : nouveau client
    # ------------------------------------------------------------------
    @reactive.effect
    @reactive.event(input.PhoneService)
    def _sync_phone():
        # Un client sans téléphone ne peut avoir que « Pas de téléphone » en lignes multiples
        if input.PhoneService() == "No":
            ui.update_select("MultipleLines", choices={"No phone service": "Pas de téléphone"})
        else:
            ui.update_select("MultipleLines", choices={"No": "Non", "Yes": "Oui"}, selected="No")

    @reactive.effect
    @reactive.event(input.InternetService)
    def _sync_internet():
        for option in INTERNET_OPTIONS:
            if input.InternetService() == "No":
                ui.update_select(option, choices={"No internet service": "Pas d'internet"})
            else:
                ui.update_select(option, choices={"No": "Non", "Yes": "Oui"}, selected="No")

    @reactive.effect
    @reactive.event(input.estimate_total)
    def _estimate_total():
        tenure, monthly = input.tenure() or 0, input.MonthlyCharges() or 0
        ui.update_numeric("TotalCharges", value=round(tenure * monthly, 2))

    def form_values() -> dict:
        client = {field: input[field]() for field in MODEL_INPUT_COLUMNS}
        client["SeniorCitizen"] = int(client["SeniorCitizen"])
        client["tenure"] = int(client["tenure"]) if client["tenure"] is not None else None
        for field in ("MonthlyCharges", "TotalCharges"):
            client[field] = float(client[field]) if client[field] is not None else None
        customer_id = (input.customer_id() or "").strip()
        if customer_id:
            client["customer_id"] = customer_id
        return client

    @reactive.effect
    @reactive.event(input.predict_btn)
    @db_safe
    def _predict():
        user = current_user()
        if user is None:
            return
        touch()
        client = form_values()
        if any(client[f] is None for f in ("tenure", "MonthlyCharges", "TotalCharges")):
            ui.notification_show("Renseignez l'ancienneté, la facture mensuelle et le total facturé.", type="error")
            return
        try:
            result = api.explain(client)
        except ApiError as error:
            last_prediction.set({"error": str(error), "details": error.details})
            return

        database.save_predictions(
            user.id, pd.DataFrame([client]), [result], result["model_version"], result["decision_threshold"],
            source="unitaire",
        )
        history_version.set(history_version() + 1)
        last_prediction.set(result)

    @render.ui
    def prediction_result():
        result = last_prediction()
        if result is None:
            return ui.card(
                ui.card_header("Résultat"),
                ui.p("Renseignez le profil du client puis cliquez sur « Évaluer le risque de départ ».",
                     class_="text-muted"),
            )
        if "error" in result:
            return ui.card(ui.card_header("Impossible d'évaluer ce client"),
                           ui.p(result["error"], class_="text-danger"),
                           error_table(result["details"]) if result["details"] else None)

        level = result["risk_level"]
        decision = ("Contacter ce client en priorité" if level == "élevé"
                    else "Contact conseillé" if result["will_churn"] else "Pas d'action nécessaire")
        return ui.card(
            ui.card_header("Résultat", ui.span(RISK_LABELS[level], class_=f"badge risk-{level} ms-2")),
            ui.div(f"{result['churn_probability']:.0%}", class_="big-number", style=f"color:{RISK_COLORS[level]}"),
            ui.p("de risque de départ", class_="text-muted mb-2"),
            gauge(result["churn_probability"], result["decision_threshold"], level),
            ui.p(ui.strong(decision), class_="mt-3 mb-1"),
            ui.p(f"Gain espéré si l'on contacte ce client : {euros(result['expected_gain_if_contacted'])}",
                 class_="small text-muted"),
            ui.h6("Pourquoi ce score ?", class_="mt-3"),
            factor_bars(result["factors"][:6]),
            ui.h6("Actions conseillées", class_="mt-3"),
            ui.tags.ol(*[ui.tags.li(action) for action in result["actions"]], class_="actions"),
            ui.p("Prédiction enregistrée dans votre historique.", class_="small text-muted mt-2"),
        )

    # ------------------------------------------------------------------
    #  Page 2 : fichier de clients
    # ------------------------------------------------------------------
    @render.download(filename="modele_clients_attrition.csv")
    def download_template():
        yield template_csv()

    @reactive.effect
    @reactive.event(input.batch_btn)
    @db_safe
    def _score_batch():
        user = current_user()
        if user is None:
            return
        touch()
        files = input.csv_file()
        if not files:
            ui.notification_show("Choisissez d'abord un fichier CSV.", type="warning")
            return
        try:
            clients = read_clients_csv(Path(files[0]["datapath"]).read_bytes())
        except CsvError as error:
            batch_state.set({"error": str(error), "details": error.details})
            return

        records = clients.to_dict(orient="records")
        for record in records:
            if record.get("customer_id") is None:
                record.pop("customer_id", None)
        try:
            with ui.Progress(min=0, max=1) as progress:
                progress.set(0.3, message="Scoring en cours…", detail=f"{len(records)} clients")
                response = api.predict_batch(records)
        except ApiError as error:
            batch_state.set({"error": str(error), "details": error.details})
            return

        predictions = response["predictions"]
        database.save_predictions(user.id, clients, predictions, response["model_version"],
                                  response["decision_threshold"], source="lot")
        history_version.set(history_version() + 1)

        results = clients.copy()
        results["churn_probability"] = [p["churn_probability"] for p in predictions]
        results["risk_level"] = [p["risk_level"] for p in predictions]
        results["will_churn"] = [p["will_churn"] for p in predictions]
        results["expected_gain"] = [p["expected_gain_if_contacted"] for p in predictions]
        params = business.CampaignParams()
        summary = business.campaign_summary(results["churn_probability"], results["MonthlyCharges"],
                                            results["will_churn"], params)
        batch_state.set({"results": results.sort_values("churn_probability", ascending=False), "summary": summary,
                         "threshold": response["decision_threshold"]})

    @render.ui
    def batch_result():
        state = batch_state()
        if state is None:
            return ui.div(
                ui.h5("Scorer un fichier de clients"),
                ui.p("Chaque client du fichier reçoit une probabilité de départ et une décision de contact. "
                     "Le bilan chiffre la campagne de rétention correspondante.", class_="text-muted"),
            )
        if "error" in state:
            return ui.card(ui.card_header("Le fichier n'a pas pu être traité"),
                           ui.p(state["error"], class_="text-danger"),
                           error_table(state["details"]) if state["details"] else None)
        s = state["summary"]
        return ui.div(
            tiles("200px",
                ui.value_box("Clients scorés", f"{s['clients']}"),
                ui.value_box("À contacter", f"{s['clients_contactes']}",
                             f"seuil de décision : {state['threshold']:.0%}"),
                ui.value_box("Gain net attendu", euros(s["gain_net_attendu"]),
                             f"coût de la campagne : {euros(s['cout_campagne'])}"),
                ui.value_box("Retour sur investissement", f"{s['roi']:.1f} €" if s["roi"] is not None else "—",
                             "gagnés par euro dépensé"),
            ),
            ui.card(
                ui.card_header("Clients du plus risqué au moins risqué",
                               ui.download_button("download_results", "Exporter (CSV)",
                                                  class_="btn-sm btn-outline-primary float-end")),
                ui.output_data_frame("batch_table"),
            ),
        )

    @render.data_frame
    def batch_table():
        state = batch_state()
        if not state or "results" not in state:
            return None
        df = state["results"]
        shown = pd.DataFrame({
            "Client": df.get("customer_id", pd.Series([None] * len(df), index=df.index)).fillna("—"),
            "Risque": (df["churn_probability"] * 100).round(1).astype(str) + " %",
            "Niveau": df["risk_level"].map(RISK_LABELS),
            "Contrat": df["Contract"].map(CHOICES["Contract"]),
            "Internet": df["InternetService"].map(CHOICES["InternetService"]),
            "Ancienneté (mois)": df["tenure"],
            "Facture (€)": df["MonthlyCharges"],
            "Gain si contacté (€)": df["expected_gain"].round(0),
        })
        return render.DataGrid(shown, width="100%", height="480px", filters=True)

    @render.download(filename=lambda: f"scores_attrition_{datetime.now():%Y%m%d_%H%M}.csv")
    def download_results():
        state = batch_state()
        if state and "results" in state:
            yield to_csv_bytes(state["results"])

    # ------------------------------------------------------------------
    #  Page 3 : historique et retour terrain
    # ------------------------------------------------------------------
    @reactive.calc
    def history() -> pd.DataFrame:
        history_version()
        user = current_user()
        if user is None:
            return pd.DataFrame()
        search = (input.filter_search() or "").strip()[:50]
        try:
            return database.get_history(user.id, risk_level=input.filter_risk() or None,
                                        outcome=input.filter_outcome() or None, search=search or None)
        except DatabaseUnavailable:
            return pd.DataFrame()

    @render.data_frame
    def history_table():
        df = history()
        if df.empty:
            return render.DataGrid(pd.DataFrame({"Information": ["Aucune prédiction pour le moment."]}))
        created = pd.to_datetime(df["created_at"], utc=True).dt.tz_convert(settings.timezone)
        shown = pd.DataFrame({
            "N°": df["id"],
            "Date": created.dt.strftime("%d/%m/%Y %H:%M"),
            "Client": df["customer_id"].fillna("—"),
            "Source": df["source"],
            "Contrat": df["contract"].map(CHOICES["Contract"]),
            "Ancienneté": df["tenure"],
            "Facture (€)": df["monthly_charges"].astype(float),
            "Risque": (df["churn_probability"] * 100).round(1).astype(str) + " %",
            "Niveau": df["risk_level"].map(RISK_LABELS),
            "Issue": df["outcome"].map(OUTCOME_LABELS),
        })
        return render.DataGrid(shown, width="100%", height="460px", selection_mode="rows")

    @db_safe
    def update_outcome(outcome: str):
        user = current_user()
        if user is None:
            return
        touch()
        selected = history_table.data_view(selected=True)
        if selected.empty or "N°" not in selected.columns:
            ui.notification_show("Sélectionnez d'abord une ou plusieurs lignes.", type="warning")
            return
        count = database.set_outcome(user.id, selected["N°"].tolist(), outcome)
        history_version.set(history_version() + 1)
        ui.notification_show(f"{count} prédiction(s) mise(s) à jour.", type="message")

    @reactive.effect
    @reactive.event(input.mark_left)
    def _mark_left():
        update_outcome("parti")

    @reactive.effect
    @reactive.event(input.mark_stayed)
    def _mark_stayed():
        update_outcome("resté")

    @reactive.effect
    @reactive.event(input.mark_unknown)
    def _mark_unknown():
        update_outcome("inconnu")

    @render.ui
    def feedback_stats():
        history_version()
        user = current_user()
        if user is None:
            return None
        try:
            s = database.get_feedback_stats(user.id)
        except DatabaseUnavailable:
            return ui.div(DB_DOWN_MESSAGE, class_="alert alert-warning")

        def pct(value):
            return "—" if value is None else f"{value:.0%}"

        return tiles("200px",
            ui.value_box("Prédictions", f"{s['total']}"),
            ui.value_box("Retours terrain saisis", f"{s['avec_retour']}", f"dont {s['partis']} départ(s)"),
            ui.value_box("Départs repérés (recall réel)", pct(s["recall_reel"]),
                         "part des clients partis que le modèle avait signalés"),
            ui.value_box("Alertes justifiées (précision réelle)", pct(s["precision_reelle"]),
                         "part des clients signalés qui sont vraiment partis"),
        )

    # ------------------------------------------------------------------
    #  Page 4 : simulateur de campagne
    # ------------------------------------------------------------------
    @reactive.calc
    def simulation_params() -> business.CampaignParams:
        return business.CampaignParams(
            offer_cost=float(input.sim_cost()),
            acceptance_rate=input.sim_acceptance() / 100,
            horizon_months=int(input.sim_horizon()),
        )

    @reactive.calc
    def portfolio() -> pd.DataFrame:
        history_version()
        user = current_user()
        if user is None:
            return pd.DataFrame()
        try:
            return database.get_portfolio(user.id)
        except DatabaseUnavailable:
            return pd.DataFrame()

    @render.ui
    def simulation():
        df = portfolio()
        if df.empty:
            return ui.p("Aucun client à simuler : évaluez d'abord des clients (page « Nouveau client » ou "
                        "« Fichier clients »).", class_="text-muted")
        params = simulation_params()
        proba, monthly = df["churn_probability"].to_numpy(), df["monthly_charges"].to_numpy()
        try:
            threshold = float(api.model_card()["decision_threshold"])
        except (ApiError, KeyError):
            threshold = 0.5

        rule_model = proba >= threshold
        rule_individual = business.should_contact(proba, monthly, params)
        s_model = business.campaign_summary(proba, monthly, rule_model, params)
        s_indiv = business.campaign_summary(proba, monthly, rule_individual, params)

        def boxes(title: str, s: dict, note: str):
            return ui.card(
                ui.card_header(title),
                tiles(
                    "150px",
                    ui.value_box("Clients à contacter", f"{s['clients_contactes']} / {s['clients']}"),
                    ui.value_box("Gain net attendu", euros(s["gain_net_attendu"])),
                    ui.value_box("ROI", f"{s['roi']:.1f} €" if s["roi"] is not None else "—", "par euro dépensé"),
                ),
                ui.p(note, class_="small text-muted"),
            )

        return ui.div(
            ui.layout_column_wrap(
                boxes(f"Règle du modèle : contacter dès {threshold:.0%} de risque", s_model,
                      "Le seuil a été choisi à l'entraînement pour maximiser le gain avec les hypothèses par défaut."),
                boxes("Règle individuelle : contacter si le gain espéré est positif", s_indiv,
                      "Tient compte de la facture de chaque client : un gros client mérite un appel même avec "
                      "un risque modéré."),
                width="420px",
            ),
            ui.card(ui.card_header("Gain attendu selon le seuil choisi"),
                    ui.output_plot("profit_plot", height="320px")),
        )

    @render.plot(alt="Gain attendu de la campagne selon le seuil de décision")
    def profit_plot():
        df = portfolio()
        if df.empty:
            return None
        params = simulation_params()
        proba, monthly = df["churn_probability"].to_numpy(), df["monthly_charges"].to_numpy()
        thresholds = np.linspace(0.01, 0.99, 99)
        gains = [business.expected_profit(proba, proba >= t, monthly, params) for t in thresholds]
        best = int(np.argmax(gains))

        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.plot(thresholds, gains, color=BLUE, lw=2.5)
        ax.axhline(0, color="black", lw=0.8)
        ax.scatter([thresholds[best]], [gains[best]], color=ORANGE, s=80, zorder=5,
                   label=f"Meilleur seuil : {thresholds[best]:.2f} ({euros(gains[best])})")
        ax.set_xlabel("Seuil de décision (on contacte si risque ≥ seuil)")
        ax.set_ylabel("Gain net attendu (€)")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3, linestyle="--")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    #  Page 5 : comprendre le modèle
    # ------------------------------------------------------------------
    @reactive.calc
    def card() -> dict | None:
        current_user()  # recharge à chaque connexion
        try:
            return api.model_card()
        except ApiError:
            return None

    @render.ui
    def model_page():
        c = card()
        if c is None:
            return ui.p("La fiche du modèle est indisponible pour le moment.", class_="text-danger")
        m, b = c["test_metrics"], c["business_metrics"]
        trained = c.get("trained_at", "")[:10]
        fairness_rows = []
        for attribute, label in (("gender", "Genre"), ("SeniorCitizen", "Senior")):
            for group, g in c["fairness"][attribute]["groupes"].items():
                group_label = GROUP_LABELS.get(group, group)
                fairness_rows.append(ui.tags.tr(
                    ui.tags.td(label), ui.tags.td(group_label), ui.tags.td(str(g["n"])),
                    ui.tags.td(f"{g['taux_depart_reel']:.0%}"), ui.tags.td(f"{g['taux_contact']:.0%}"),
                    ui.tags.td(f"{g['recall']:.0%}"), ui.tags.td(f"{g['precision']:.0%}"),
                ))
        return ui.div(
            ui.p(f"Modèle {c['model']} entraîné le {trained} sur {c['n_train']} clients, évalué sur "
                 f"{c['n_test']} clients jamais vus pendant l'entraînement. Seuil de décision : "
                 f"{c['decision_threshold']:.0%}.", class_="lead"),
            tiles("180px",
                ui.value_box("AUC-ROC", f"{m['roc_auc']:.3f}", "capacité à classer un partant avant un fidèle"),
                ui.value_box("Recall", f"{m['recall']:.0%}", "part des partants repérés"),
                ui.value_box("Précision", f"{m['precision']:.0%}", "part des alertes justifiées"),
                ui.value_box("Lift top 10 %", f"×{m['lift_top10']:.1f}", "vs un appel au hasard"),
                ui.value_box("Gain sur le test", euros(b["gain_campagne_modele"]),
                             f"contre {euros(b['gain_contacter_tout_le_monde'])} en contactant tout le monde"),
            ),
            ui.layout_columns(
                ui.card(ui.card_header("Variables les plus influentes (SHAP)"),
                        ui.output_plot("shap_plot", height="420px")),
                ui.card(
                    ui.card_header("Contrôle d'équité"),
                    ui.p("Le genre n'est pas utilisé par le modèle. On vérifie qu'il ne traite pas un groupe "
                         "moins bien qu'un autre.", class_="small text-muted"),
                    ui.tags.table(
                        ui.tags.thead(ui.tags.tr(*[ui.tags.th(h) for h in
                                                   ("", "Groupe", "Clients", "Départs réels", "Contactés",
                                                    "Recall", "Précision")])),
                        ui.tags.tbody(*fairness_rows),
                        class_="table table-sm",
                    ),
                    ui.p("Les seniors sont plus souvent contactés parce qu'ils partent réellement plus "
                         "(environ 44 % contre 23 %), pas à cause de leur âge en tant que tel.",
                         class_="small text-muted"),
                ),
                col_widths=[6, 6],
            ),
        )

    @render.plot(alt="Importance moyenne des variables selon SHAP")
    def shap_plot():
        c = card()
        if c is None:
            return None
        top = pd.DataFrame(c["shap_top_features"]).head(12).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(top["variable"], top["importance"], color=BLUE)
        ax.set_xlabel("Impact moyen sur le score (|SHAP|)")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        return fig


shiny_app = App(app_ui, server, static_assets=WWW_DIR)
# En-têtes de sécurité ajoutés à toutes les réponses (voir security.py)
app = SecurityHeadersMiddleware(shiny_app)
