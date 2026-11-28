"""Mise en forme des emails envoyés par le notifier.

Trois types d'emails :
  - alerte (déclenchée ou résolue), reçue d'Alertmanager ;
  - résultat d'un réentraînement (nouveau modèle promu ou challenger rejeté) ;
  - rapport hebdomadaire pour le service rétention.

Chaque email existe en deux versions : HTML (lisible et coloré) et texte brut (pour
les messageries qui n'affichent pas le HTML). Toute valeur venue de l'extérieur
(texte d'alerte, identifiant client…) passe par html.escape avant d'être insérée :
un texte piégé ne peut pas injecter de code dans l'email.

Ces fonctions ne font aucun envoi : elles renvoient (sujet, texte, html). On peut
donc les tester sans serveur de messagerie.
"""

from datetime import datetime
from html import escape

BLUE, ORANGE, GREEN, RED, GREY = "#2563EB", "#F97316", "#16A34A", "#DC2626", "#64748B"
SEVERITY = {"critical": ("CRITIQUE", RED), "warning": ("ATTENTION", ORANGE)}
CATEGORY = {"technique": "Technique", "modele": "Modèle", "metier": "Métier"}


def _layout(title: str, color: str, body: str) -> str:
    """Gabarit commun : bandeau coloré, contenu, pied de page."""
    return f"""<!doctype html>
<html lang="fr"><body style="margin:0;background:#f1f5f9;font-family:Segoe UI,Arial,sans-serif;color:#0f172a">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0"><tr><td align="center" style="padding:24px">
<table role="presentation" width="640" cellpadding="0" cellspacing="0"
 style="background:#ffffff;border-radius:12px;overflow:hidden;border:1px solid #e2e8f0">
<tr><td style="background:{color};padding:18px 24px;color:#ffffff;font-size:18px;font-weight:700">{title}</td></tr>
<tr><td style="padding:20px 24px;font-size:14px;line-height:1.55">{body}</td></tr>
<tr><td style="padding:14px 24px;background:#f8fafc;color:{GREY};font-size:12px">
Attrition · surveillance automatique du modèle de prédiction des départs clients.<br>
Email envoyé automatiquement, merci de ne pas y répondre.</td></tr>
</table></td></tr></table></body></html>"""


def _table(rows: list[tuple[str, str]]) -> str:
    cells = "".join(
        f'<tr><td style="padding:6px 10px;color:{GREY};border-bottom:1px solid #f1f5f9">{escape(k)}</td>'
        f'<td style="padding:6px 10px;font-weight:600;border-bottom:1px solid #f1f5f9">{escape(v)}</td></tr>'
        for k, v in rows
    )
    return f'<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;width:100%">{cells}</table>'


def _format_time(value: str | None) -> str:
    """Date ISO d'Alertmanager -> « 27/11/2026 14:05 UTC » (ou chaîne vide)."""
    if not value or value.startswith("0001"):
        return ""
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%d/%m/%Y %H:%M UTC")
    except ValueError:
        return ""


# ==========================================================================
#  Alertes
# ==========================================================================
def alert_email(payload: dict, retrain_requested: bool = False) -> tuple[str, str, str]:
    """Email pour un groupe d'alertes reçu d'Alertmanager (format webhook v4)."""
    alerts = payload.get("alerts", [])
    status = payload.get("status", "firing")
    first = alerts[0] if alerts else {}
    labels = first.get("labels", {})
    annotations = first.get("annotations", {})

    severity_label, color = SEVERITY.get(labels.get("severity", "warning"), ("INFO", BLUE))
    name = labels.get("alertname", "Alerte")
    summary = annotations.get("summary", name)
    resolved = status == "resolved"
    if resolved:
        color, prefix = GREEN, "RÉSOLU"
    else:
        prefix = severity_label

    subject = f"[Attrition][{prefix}] {summary}"
    title = f"{'✅ Problème résolu' if resolved else '⚠️ Alerte'} : {escape(summary)}"

    blocks = []
    for alert in alerts:
        a_labels, a_annot = alert.get("labels", {}), alert.get("annotations", {})
        rows = [
            ("Alerte", a_labels.get("alertname", "")),
            ("Gravité", SEVERITY.get(a_labels.get("severity", ""), (a_labels.get("severity", ""), ""))[0]),
            ("Domaine", CATEGORY.get(a_labels.get("category", ""), a_labels.get("category", ""))),
            ("Début", _format_time(alert.get("startsAt"))),
        ]
        if alert.get("status") == "resolved":
            rows.append(("Fin", _format_time(alert.get("endsAt"))))
        blocks.append(
            f'<p style="margin:0 0 10px">{escape(a_annot.get("description", ""))}</p>' + _table(rows)
        )

    advice = ""
    if not resolved and labels.get("category") == "modele":
        advice = (
            '<p style="margin-top:16px;padding:12px;background:#eff6ff;border-radius:8px">'
            + ("Un réentraînement automatique a été lancé. Vous recevrez son résultat par email."
               if retrain_requested else
               "Un réentraînement du modèle est recommandé : "
               "<code>docker compose -f docker-compose.yml -f docker-compose.monitoring.yml "
               "exec trainer python retrain_service.py --once</code>")
            + "</p>"
        )
    links = (
        '<p style="margin-top:16px">Tableaux de bord : <a href="http://127.0.0.1:3010">Grafana</a> · '
        '<a href="http://127.0.0.1:9091/alerts">alertes Prometheus</a> · '
        '<a href="http://127.0.0.1:8086">rapports de dérive</a></p>'
    )
    html_body = _layout(title, color, "".join(blocks) + advice + links)

    text_lines = [subject, ""]
    for alert in alerts:
        text_lines.append(f"- {alert.get('labels', {}).get('alertname', '')} : "
                          f"{alert.get('annotations', {}).get('description', '')}")
    if retrain_requested:
        text_lines += ["", "Un réentraînement automatique a été lancé."]
    return subject, "\n".join(text_lines), html_body


# ==========================================================================
#  Réentraînement
# ==========================================================================
def retrain_email(result: dict) -> tuple[str, str, str]:
    """Résultat d'un duel champion / challenger."""
    promoted = bool(result.get("promoted"))
    champion, challenger = result.get("champion", {}), result.get("challenger", {})

    def fmt(value, pattern="{:.3f}"):
        return pattern.format(value) if isinstance(value, int | float) else "—"

    rows = [
        ("Déclenchement", str(result.get("trigger", "manuel"))),
        ("Clients d'entraînement", str(result.get("n_train", "—"))),
        ("dont issues saisies par les conseillers", str(result.get("n_feedback_train", "—"))),
        ("Clients d'évaluation (communs aux deux modèles)", str(result.get("n_eval", "—"))),
        ("AUC-PR champion → challenger",
         f"{fmt(champion.get('average_precision'))} → {fmt(challenger.get('average_precision'))}"),
        ("Recall champion → challenger", f"{fmt(champion.get('recall'))} → {fmt(challenger.get('recall'))}"),
        ("Gain de campagne champion → challenger",
         f"{fmt(champion.get('gain'), '{:,.0f} €')} → {fmt(challenger.get('gain'), '{:,.0f} €')}"),
    ]
    reasons = "".join(f"<li>{escape(r)}</li>" for r in result.get("reasons", []))

    if result.get("failed"):
        subject = "[Attrition][MODÈLE] Échec du réentraînement, le champion reste en place"
        color, title = RED, "Le réentraînement a échoué"
        next_step = ("<p>Le modèle en production n'a pas été modifié. Consulter les logs : "
                     "<code>docker compose … logs trainer</code></p>")
    elif promoted:
        subject = "[Attrition][MODÈLE] Nouveau modèle promu champion"
        color, title = GREEN, "🏆 Le challenger devient champion"
        next_step = (
            "<p>Le nouveau modèle a été enregistré dans <code>Save_models/</code> et dans le registre MLflow "
            "(alias <b>champion</b>). Pour le mettre en production : vérifier, committer, puis pousser un tag "
            "<code>vX.Y.Z</code>. La CI rejouera tous les tests avant de publier la nouvelle image de l'API.</p>"
        )
    else:
        subject = "[Attrition][MODÈLE] Challenger rejeté, le champion reste en place"
        color, title = BLUE, "Le champion reste en place"
        next_step = "<p>Aucune action nécessaire : le modèle en production reste le meilleur.</p>"

    body = (_table(rows) + (f"<p style='margin-top:14px'><b>Décision :</b></p><ul>{reasons}</ul>" if reasons else "")
            + next_step)
    text = "\n".join([subject, ""] + [f"{k} : {v}" for k, v in rows] + [""] + result.get("reasons", []))
    return subject, text, _layout(title, color, body)


# ==========================================================================
#  Rapport hebdomadaire
# ==========================================================================
def weekly_report_email(stats: dict) -> tuple[str, str, str]:
    """Rapport du lundi : activité de la semaine, santé du modèle, clients à appeler en priorité."""
    def pct(value):
        return f"{value:.0%}" if isinstance(value, int | float) and value == value else "—"

    def euros(value):
        return f"{value:,.0f} €".replace(",", " ") if isinstance(value, int | float) else "—"

    week = stats.get("week", {})
    model = stats.get("model", {})
    campaign = stats.get("campaign", {})
    alerts = stats.get("firing_alerts", [])

    activity = _table([
        ("Clients scorés cette semaine", str(week.get("predictions", 0))),
        ("dont à contacter", str(week.get("to_contact", 0))),
        ("Issues saisies par les conseillers", str(week.get("outcomes", 0))),
        ("dont clients partis", str(week.get("left", 0))),
    ])
    health = _table([
        ("Variables en dérive", pct(model.get("drift_share"))),
        ("Recall réel (partants repérés)", pct(model.get("live_recall"))),
        ("Précision réelle (alertes justifiées)", pct(model.get("live_precision"))),
        ("Alertes en cours", str(len(alerts)) + (" : " + ", ".join(alerts) if alerts else "")),
    ])
    campaign_rows = _table([
        ("Clients à contacter (issue encore inconnue)", str(campaign.get("clients_contactes", 0))),
        ("Coût de la campagne", euros(campaign.get("cout_campagne"))),
        ("Gain net attendu", euros(campaign.get("gain_net_attendu"))),
    ])

    top = stats.get("top_clients", [])
    top_rows = "".join(
        f"<tr><td style='padding:5px 8px'>{escape(str(c.get('customer_id') or '—'))}</td>"
        f"<td style='padding:5px 8px;text-align:right;font-weight:700;color:{RED}'>{c['churn_probability']:.0%}</td>"
        f"<td style='padding:5px 8px;text-align:right'>{c['monthly_charges']:.0f} €</td>"
        f"<td style='padding:5px 8px'>{escape(str(c.get('contract', '')))}</td></tr>"
        for c in top
    )
    top_table = (
        "<table cellpadding='0' cellspacing='0' style='border-collapse:collapse;width:100%;font-size:13px'>"
        "<tr style='background:#f8fafc'><th align='left' style='padding:5px 8px'>Client</th>"
        "<th align='right' style='padding:5px 8px'>Risque</th><th align='right' style='padding:5px 8px'>Facture</th>"
        f"<th align='left' style='padding:5px 8px'>Contrat</th></tr>{top_rows}</table>"
        if top else "<p>Aucun client à risque en attente.</p>"
    )

    period = stats.get("period", "")
    subject = f"[Attrition] Rapport hebdomadaire {period}".strip()
    body = (
        f"<h3 style='margin-top:0'>Activité de la semaine</h3>{activity}"
        f"<h3>Santé du modèle</h3>{health}"
        f"<h3>Campagne de rétention conseillée</h3>{campaign_rows}"
        f"<h3>Les {len(top)} clients à appeler en priorité</h3>{top_table}"
    )
    text = "\n".join([
        subject, "",
        f"Clients scorés : {week.get('predictions', 0)} (à contacter : {week.get('to_contact', 0)})",
        f"Issues saisies : {week.get('outcomes', 0)} (partis : {week.get('left', 0)})",
        f"Recall réel : {pct(model.get('live_recall'))} | Dérive : {pct(model.get('drift_share'))}",
        f"Gain net attendu de la campagne : {euros(campaign.get('gain_net_attendu'))}",
    ])
    return subject, text, _layout("📊 Rapport hebdomadaire de rétention", BLUE, body)
