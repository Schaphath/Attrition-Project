"""Tests de la surveillance : emails, notifier et règles du réentraînement champion / challenger.

python -m pytest Tests/test_monitoring.py -v
"""

import importlib
import json

import pytest

from attrition.config import QUALITY_GATES, TARGET
from Tests.conftest import PROJECT_DIR


@pytest.fixture(scope="module")
def emails():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(PROJECT_DIR / "Monitoring" / "notifier"))
        yield importlib.import_module("emails")


@pytest.fixture(scope="module")
def notifier(emails):
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("NOTIFIER_TOKEN", "jeton-de-test-0123456789abcdef")
        monkeypatch.setenv("ALERT_EMAIL_TO", "equipe@example.com")
        monkeypatch.syspath_prepend(str(PROJECT_DIR / "Monitoring" / "notifier"))
        yield importlib.import_module("notifier")


@pytest.fixture(scope="module")
def retrain():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(PROJECT_DIR / "Model"))
        yield importlib.import_module("retrain")


def alert_payload(status="firing", summary="Le profil des clients a changé", category="modele"):
    return {
        "status": status,
        "alerts": [{
            "status": status,
            "labels": {"alertname": "DeriveDesDonnees", "severity": "warning", "category": category},
            "annotations": {"summary": summary, "description": "60 % des variables ont dérivé."},
            "startsAt": "2026-11-27T10:00:00Z",
            "endsAt": "2026-11-27T12:00:00Z" if status == "resolved" else "0001-01-01T00:00:00Z",
        }],
    }


# ==========================================================================
#  Mise en forme des emails
# ==========================================================================
class TestEmails:
    def test_alerte_declenchee(self, emails):
        subject, text, html = emails.alert_email(alert_payload())
        assert subject == "[Attrition][ATTENTION] Le profil des clients a changé"
        assert "60 % des variables" in html and "60 % des variables" in text
        assert "réentraînement du modèle est recommandé" in html

    def test_alerte_resolue(self, emails):
        subject, _, html = emails.alert_email(alert_payload(status="resolved"))
        assert subject.startswith("[Attrition][RÉSOLU]")
        assert "Problème résolu" in html and "27/11/2026 12:00 UTC" in html

    def test_reentrainement_annonce_quand_il_est_lance(self, emails):
        _, text, html = emails.alert_email(alert_payload(), retrain_requested=True)
        assert "réentraînement automatique a été lancé" in html.lower()
        assert "réentraînement automatique a été lancé" in text.lower()

    def test_aucun_code_injecte_dans_l_email(self, emails):
        payload = alert_payload(summary="<script>alert('x')</script>")
        payload["alerts"][0]["annotations"]["description"] = '<img src=x onerror="vol()">'
        _, _, html = emails.alert_email(payload)
        assert "<script>" not in html and "<img" not in html
        assert "&lt;script&gt;" in html

    def test_resultat_reentrainement(self, emails):
        result = {"promoted": True, "trigger": "alerte", "n_train": 6000, "n_feedback_train": 300, "n_eval": 1500,
                  "champion": {"average_precision": 0.66, "recall": 0.80, "gain": 39000},
                  "challenger": {"average_precision": 0.69, "recall": 0.82, "gain": 41000},
                  "reasons": ["AUC-PR améliorée de +0.0300."]}
        subject, _, html = emails.retrain_email(result)
        assert "promu" in subject
        assert "0.660 → 0.690" in html
        subject, _, _ = emails.retrain_email({**result, "promoted": False})
        assert "rejeté" in subject

    def test_rapport_hebdomadaire(self, emails):
        stats = {
            "period": "du 20/11 au 27/11/2026",
            "week": {"predictions": 120, "to_contact": 50, "outcomes": 30, "left": 9},
            "model": {"drift_share": 0.2, "live_recall": 0.78, "live_precision": None},
            "campaign": {"clients_contactes": 50, "cout_campagne": 3500, "gain_net_attendu": 8200.5},
            "top_clients": [{"customer_id": "<b>CLI-1</b>", "churn_probability": 0.91, "monthly_charges": 99.0,
                             "contract": "Month-to-month"}],
            "firing_alerts": ["DeriveDesDonnees"],
        }
        subject, text, html = emails.weekly_report_email(stats)
        assert "20/11" in subject
        assert "91%" in html and "&lt;b&gt;CLI-1" in html
        assert "8 200 €" in text


# ==========================================================================
#  Notifier : jeton et envoi SMTP
# ==========================================================================
class FakeSMTP:
    sent: list = []

    def __init__(self, host, port, timeout):
        self.host, self.port = host, port

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def starttls(self, context):
        pass

    def login(self, user, password):
        pass

    def send_message(self, message):
        FakeSMTP.sent.append(message)


class TestNotifier:
    def test_jeton(self, notifier):
        assert notifier.token_ok("jeton-de-test-0123456789abcdef")
        assert not notifier.token_ok("mauvais")
        assert not notifier.token_ok(None)

    def test_envoi_email(self, notifier, monkeypatch):
        FakeSMTP.sent = []
        monkeypatch.setattr(notifier.smtplib, "SMTP", FakeSMTP)
        ok = notifier.send_email("alerte", ["a@example.com"], "Sujet\r\nBcc: pirate@example.com", "texte",
                                 "<p>html</p>")
        assert ok
        message = FakeSMTP.sent[0]
        # Le retour à la ligne glissé dans le sujet ne crée pas d'en-tête supplémentaire
        assert message["Bcc"] is None
        assert "\n" not in message["Subject"]
        assert message.get_body(("html",)).get_content().strip() == "<p>html</p>"

    def test_echec_smtp_sans_plantage(self, notifier, monkeypatch):
        def broken(*args, **kwargs):
            raise OSError("serveur injoignable")

        monkeypatch.setattr(notifier.smtplib, "SMTP", broken)
        assert notifier.send_email("alerte", ["a@example.com"], "s", "t", "<p>h</p>") is False

    def test_pas_de_destinataire(self, notifier):
        assert notifier.send_email("alerte", [], "s", "t", "h") is False


# ==========================================================================
#  Réentraînement champion / challenger
# ==========================================================================
def scores(**overrides):
    base = {"average_precision": 0.67, "roc_auc": 0.85, "recall": 0.80, "brier": 0.13, "gain": 40000,
            "gender_recall_gap": 0.03}
    return {**base, **overrides}


class TestChampionChallenger:
    def test_challenger_nettement_meilleur_promu(self, retrain):
        promoted, reasons = retrain.decide(scores(), scores(average_precision=0.69, gain=41000))
        assert promoted
        assert "devient champion" in reasons[-1]

    def test_amelioration_trop_faible(self, retrain):
        promoted, reasons = retrain.decide(scores(), scores(average_precision=0.672))
        assert not promoted
        assert any("insuffisante" in r for r in reasons)

    def test_seuil_de_qualite_non_atteint(self, retrain):
        challenger = scores(average_precision=0.70, recall=QUALITY_GATES["recall"] - 0.05)
        promoted, reasons = retrain.decide(scores(), challenger)
        assert not promoted
        assert any("recall" in r for r in reasons)

    def test_modele_inequitable_refuse(self, retrain):
        promoted, reasons = retrain.decide(scores(), scores(average_precision=0.70, gender_recall_gap=0.2))
        assert not promoted
        assert any("hommes / femmes" in r for r in reasons)

    def test_gain_de_campagne_en_baisse_refuse(self, retrain):
        promoted, reasons = retrain.decide(scores(), scores(average_precision=0.70, gain=35000))
        assert not promoted
        assert any("Gain de campagne en baisse" in r for r in reasons)

    def test_jeu_d_evaluation_jamais_vu_par_le_champion(self, retrain, dataset):
        feedback = dataset.sample(100, random_state=7)[retrain.MODEL_INPUT_COLUMNS + [TARGET]]
        train, evaluation, n_fb_train = retrain.build_datasets(dataset, feedback)
        assert n_fb_train == 70
        # Le jeu de test d'origine (20 %) + 30 % des retours
        assert len(evaluation) == round(len(dataset) * 0.2) + 30
        assert len(train) == len(dataset) - round(len(dataset) * 0.2) + 70

    def test_promotion_tout_ou_rien(self, retrain, tmp_path, monkeypatch):
        """Une panne au milieu de la promotion doit laisser l'ancien champion intact."""
        models, candidate = tmp_path / "models", tmp_path / "candidat"
        models.mkdir()
        candidate.mkdir()
        for name in retrain.ARTIFACTS:
            (models / name).write_text(f"ancien {name}")
            (candidate / name).write_text(f"nouveau {name}")

        real_replace, calls = retrain.os.replace, []

        def flaky_replace(src, dst):
            calls.append(dst)
            if len(calls) == 2:  # le deuxième fichier échoue
                raise OSError("disque plein")
            real_replace(src, dst)

        monkeypatch.setattr(retrain.os, "replace", flaky_replace)
        with pytest.raises(OSError):
            retrain.promote(candidate, models)
        for name in retrain.ARTIFACTS:
            assert (models / name).read_text() == f"ancien {name}"
        assert not list(models.glob(".*.nouveau"))  # aucun fichier provisoire oublié

        monkeypatch.setattr(retrain.os, "replace", real_replace)
        archive = retrain.promote(candidate, models)
        for name in retrain.ARTIFACTS:
            assert (models / name).read_text() == f"nouveau {name}"
            assert (archive / name).read_text() == f"ancien {name}"

    def test_email_en_cas_d_echec(self, emails):
        subject, _, html = emails.retrain_email({"promoted": False, "failed": True, "reasons": ["Erreur."]})
        assert "Échec du réentraînement" in subject
        assert "n'a pas été modifié" in html

    def test_peu_de_retours_tous_en_entrainement(self, retrain, dataset):
        feedback = dataset.head(10)[retrain.MODEL_INPUT_COLUMNS + [TARGET]]
        _, evaluation, n_fb_train = retrain.build_datasets(dataset, feedback)
        assert n_fb_train == 10
        assert len(evaluation) == round(len(dataset) * 0.2)


def test_configuration_des_alertes_lisible():
    """Les fichiers de règles et de tableaux de bord doivent être valides."""
    import yaml

    rules = yaml.safe_load((PROJECT_DIR / "Monitoring" / "prometheus" / "alerts.yml").read_text(encoding="utf-8"))
    names = {r["alert"] for g in rules["groups"] for r in g["rules"]}
    assert {"ApiIndisponible", "DeriveDesDonnees", "RecallReelEnBaisse", "HausseClientsARisque"} <= names
    for group in rules["groups"]:
        for rule in group["rules"]:
            assert rule["labels"]["severity"] in {"critical", "warning"}
            assert rule["annotations"]["summary"] and rule["annotations"]["description"]
    for dashboard in (PROJECT_DIR / "Monitoring" / "grafana" / "dashboards").glob("*.json"):
        assert json.loads(dashboard.read_text(encoding="utf-8"))["panels"]
