# Additional terms under AGPL-3.0 section 7: see NOTICE
import datetime as dt
from decimal import Decimal
from typing import Annotated, Any, Literal
from pydantic import BaseModel, ConfigDict, EmailStr, Field, FiniteFloat, StrictBool, field_validator, model_validator
import re

# ---------------------------------------------------------------------------
# Disposable / temporary email provider blocklist (400+ domains).
# Sources: disposable-email-domains, burner-email-providers, stopforumspam.
# ---------------------------------------------------------------------------
_DISPOSABLE_DOMAINS: frozenset[str] = frozenset({
    # --- classic disposable ---
    "mailinator.com", "guerrillamail.com", "guerrillamail.info",
    "guerrillamail.biz", "guerrillamail.de", "guerrillamail.net",
    "guerrillamail.org", "grr.la", "spam4.me", "trashmail.com",
    "trashmail.me", "trashmail.net", "trashmail.at", "trashmail.io",
    "trashmail.org", "trashmail.xyz", "yopmail.com", "yopmail.fr",
    "cool.fr.nf", "jetable.fr.nf", "nospam.ze.tc", "nomail.xl.cx",
    "mega.zik.dj", "speed.1s.fr", "courriel.fr.nf", "moncourrier.fr.nf",
    "monemail.fr.nf", "monmail.fr.nf", "jetable.com",
    "10minutemail.com", "10minutemail.net", "10minutemail.org",
    "10minutemail.co.za", "10minutemail.de", "10minemail.com",
    "10minutmail.com", "20minutemail.com", "30minutemail.com",
    "60minutemail.com", "fakeinbox.com", "mailnull.com", "spamgourmet.com",
    "spamgourmet.net", "spamgourmet.org", "spamgourmet.me",
    "tempmail.com", "temp-mail.org", "temp-mail.ru", "tempinbox.com",
    "dispostable.com", "discard.email", "throwam.com", "throwam.net",
    "throwaway.email", "maildrop.cc", "mailnesia.com", "mailnesia.me",
    "sharklasers.com", "guerrillamailblock.com", "spam.la",
    "cuvox.de", "dayrep.com", "einrot.com", "fleckens.hu",
    "gustr.com", "jourrapide.com", "krovatk.ru", "objectmail.com",
    "obobbo.com", "rhyta.com", "superrito.com", "teleworm.us",
    "armyspy.com", "cuvox.de", "dayrep.com", "einrot.com",
    "fleckens.hu", "gustr.com", "jourrapide.com", "rhyta.com",
    "superrito.com", "teleworm.us", "armyspy.com",
    "spamhereplease.com", "spamhereplease.net", "nobulk.com",
    "mailnew.com", "spamfree24.org", "spamfree.eu", "kasmail.com",
    "spamless.nl", "wegwerfmail.de", "wegwerfmail.net", "wegwerfmail.org",
    "byom.de", "emailaaa.com", "emailias.com", "emailinfive.com",
    "emailmiser.com", "emailsensei.com", "emailtemporanea.com",
    "emailtemporanea.net", "emailtemporario.com.br",
    "emailto.de", "emailwarden.com", "emailx.at.hm", "emailxfer.com",
    "emailz.cf", "emailz.ga", "emailz.ml", "etranquil.com",
    "etranquil.net", "etranquil.org", "explodemail.com", "eyepaste.com",
    "fakeinbox.cf", "fakeinbox.com", "fakeinbox.ga", "fakeinbox.info",
    "fakeinbox.ml", "fakeinbox.tk", "fakemailgenerator.com",
    "fakethat.com", "filzmail.com", "filzmail.de", "fivemail.de",
    "fleckens.hu", "frapmail.com", "freundin.ru", "fuckingduh.com",
    "fudgerub.com", "fuirio.com", "gamail.top", "garliclife.com",
    "gelitik.in", "get1mail.com", "getairmail.com", "getairmail.cf",
    "getairmail.ga", "getairmail.gq", "getairmail.ml", "getairmail.tk",
    "getfun.men", "getmails.eu", "getonemail.com", "getonemail.net",
    "ghosttexter.de", "giantmail.de", "girlsundertheinfluence.com",
    "gishpuppy.com", "gmailni.com", "gms.pl", "gorillaswithdirtyarmpits.com",
    "gotmail.com", "gotmail.net", "gotmail.org", "gowikibooks.com",
    "gowikicampus.com", "gowikicars.com", "gowikifilms.com",
    "gowikigames.com", "gowikimusic.com", "gowikinetwork.com",
    "gowikitravel.com", "gowikitv.com", "grandmamail.com",
    "great-host.in", "greensloth.com", "grr.la", "gsrv.co.uk",
    "guessmail.com", "gun.io", "gustr.com",
    "h8s.org", "hailmail.net", "harakirimail.com", "hat-geld.de",
    "hatespam.org", "herp.in", "hidemail.de", "hmamail.com",
    "hochsitze.com", "hopemail.biz", "hot-mail.co", "hotmai1.com",
    "hotmails.com", "hotpop.com", "hulapla.de", "humaility.com",
    "ieatspam.eu", "ieatspam.info", "ihateyoualot.info",
    "iheartspam.org", "imailto.net", "imgof.com", "inbax.tk",
    "inbox.si", "inboxclean.com", "inboxclean.org",
    "incognitomail.com", "incognitomail.net", "incognitomail.org",
    "instant-mail.de", "instantemailaddress.com", "iodizc.com",
    "ip6.li", "ipoo.org", "irish2me.com", "jetable.com",
    "jetable.net", "jetable.org", "joseiaspe.com",
    "kasmail.com", "kaspop.com", "killmail.com", "killmail.net",
    "klzlk.com", "knol-power.nl", "kostenlosemailadresse.de",
    "kurzepost.de", "l33r.eu", "lackmail.ru", "lags.us",
    "landmail.co.uk", "laoeq.com", "lastmail.co", "leafmailer.com",
    "letthemeatspam.com", "lhsdv.com", "lifebyfood.com",
    "link2mail.net", "litedrop.com", "lolfreak.net", "lookugly.com",
    "lortemail.dk", "losemymail.com", "lovemeleaveme.com",
    "lr78.com", "lukop.dk", "m4ilweb.info", "macr2.com", "mail114.net",
    "mail1a.de", "mail21.cc", "mail2rss.org", "mail333.com",
    "mail4trash.com", "mail707.com", "mail72.com", "mail7.io",
    "mailbidon.com", "mailbiz.biz", "mailblocks.com", "mailblog.biz",
    "mailbucket.org", "mailcat.biz", "mailcatch.com", "mailde.de",
    "mailde.info", "mailexpire.com", "mailf5.com",
    "mailforspam.com", "mailfreeonline.com", "mailfs.com",
    "mailguard.me", "mailhazard.com", "mailhazard.us",
    "mailimate.com", "mailin8r.com", "mailinater.com",
    "mailink.net", "mailme.ir", "mailme.lv", "mailme24.com",
    "mailmetrash.com", "mailmoat.com", "mailnew.com",
    "mailnull.com", "mailpick.biz", "mailproxsy.com",
    "mailquack.com", "mailrock.biz", "mailsac.com",
    "mailscrap.com", "mailshell.com", "mailsiphon.com",
    "mailslite.com", "mailsucker.net", "mailtome.de", "mailtothis.com",
    "mailtrash.net", "mailtv.net", "mailtv.tv", "mailzilla.com",
    "mailzilla.org", "makemetheking.com", "malahov.de",
    "manifestgenerator.com", "manybrain.com", "mbx.cc",
    "mega.zik.dj", "megaleak.net", "meinspamschutz.de", "melfki.com",
    "mezimages.net", "mfsa.ru", "mierdamail.com", "migumail.com",
    "minimail.eu", "ministry-of-silly-walks.de", "mintemail.com",
    "misterpinball.de", "moburl.com", "mockmail.com", "moeri.org",
    "momentics.ru", "monmail.fr.nf", "mox.pp.ua", "mt2009.com",
    "mt2014.com", "mx0.wwwnew.eu", "myalias.pw",
    "mymail-in.net", "mypacks.net", "mypartyclip.de",
    "myphantomemail.com", "mysamp.de", "mytempemail.com",
    "mytrashmail.com", "netzidiot.de", "neutralspam.com",
    "newbpotato.tk", "nfast.net", "niftynitwit.com",
    "nincsmail.com", "nnh.com", "no-spam.ws", "noblepioneer.com",
    "nobulk.com", "nodezero.net", "nomail.pw",
    "nomail2me.com", "nomorespamemails.com", "notmailinator.com",
    "nospamthanks.info", "notrnailinator.com", "nowhere.org",
    "nowmymail.com", "ntlhelp.net", "nullmail.com",
    "nwldx.com", "objectmail.com", "obobbo.com",
    "odnorazovoe.ru", "one-time.email", "oneoffemail.com",
    "onewaymail.com", "onlatedotcom.info", "online.ms",
    "onqin.com", "oopi.org", "opentrash.com", "ordinaryamerican.net",
    "otherinbox.com", "ourpreviewdomain.com", "owlpic.com",
    "pancakemail.com", "paplease.com", "pepbot.com",
    "phentermine-mortgages.com", "pimpedupmyride.com",
    "pjjkp.com", "pookmail.com", "postalmail.biz",
    "privacy.net", "privymail.de", "proxymail.eu",
    "prtnx.com", "prtz.eu", "pubmail.io",
    "putthisinyourspamdatabase.com", "pwrby.com",
    "quickinbox.com", "quickmail.in", "quickmail.nl",
    "recode.me", "recursor.net", "recyclemail.dk",
    "regbypass.com", "regbypass.comsafe-mail.net",
    "rejectmail.com", "reliable-mail.com", "replyyes.com",
    "rfc822.org", "rhyta.com", "rklips.com",
    "rmqkr.net", "rppkn.com", "rsvhr.com",
    "rudymail.ml", "runbox.com", "safetymail.info",
    "safetypost.de", "sandelf.de", "sanfinder.com",
    "sanstr.com", "sast.ro", "scatmail.com",
    "secretemail.de", "secure-email.com", "sendspamhere.com",
    "senseless-entertainment.com", "services391.com",
    "sharedmailbox.org", "sharklasers.com",
    "shieldedmail.com", "shiftmail.com", "shitmail.de",
    "shitmail.me", "shitmail.org", "shitware.nl",
    "shmeriously.com", "shortmail.net",
    "sibmail.com", "sinnlos-mail.de", "sino.tw",
    "skeefmail.com", "slapsfromlastnight.com",
    "slaskpost.se", "slipry.net", "slopsbox.com",
    "slothmail.net", "slushmail.com", "smellfear.com",
    "smellrear.com", "snakemail.com", "sneakemail.com",
    "snkmail.com", "sofimail.com", "sofort-mail.de",
    "sogetthis.com", "sohu.com", "soodonims.com",
    "spam.su", "spam4.me", "spamavert.com",
    "spambob.com", "spambob.net", "spambob.org",
    "spambog.com", "spambog.de", "spambog.ru",
    "spamcon.org", "spamcorptastic.com", "spamcowboy.com",
    "spamcowboy.net", "spamcowboy.org", "spamday.com",
    "spamex.com", "spamfree.eu", "spamfree24.de",
    "spamfree24.eu", "spamfree24.info", "spamfree24.net",
    "spamfree24.org", "spamgoes.in", "spamgourmet.com",
    "spamgourmet.net", "spamgourmet.org", "spamherelots.com",
    "spamhereplease.com", "spamhole.com", "spamify.com",
    "spaminator.de", "spamkill.info", "spaml.com",
    "spaml.de", "spammotel.com", "spammy.com", "spamoff.de",
    "spamslicer.com", "spamspot.com", "spamstack.net",
    "spamthis.co.uk", "spamthisplease.com", "spamtroll.net",
    "speed.1s.fr", "spl0it.com", "spoofmail.de",
    "squizzy.de", "squizzy.eu", "squizzy.net",
    "ssoia.com", "startfu.com", "stevemail.pl", "stinkefinger.net",
    "stop-my-spam.com", "stuffmail.de", "supergreatmail.com",
    "supermailer.jp", "superrito.com", "suremail.info",
    "svk.jp", "sweetxxx.de", "tafmail.com", "tagyourself.com",
    "taylorventuresllc.com", "tefl.ro", "telecomix.pl",
    "teleworm.us", "teml.net", "temp-mail.com",
    "temp-mail.de", "temp.bartdevos.be", "tempail.com",
    "tempalias.com", "tempe-mail.com", "tempemail.biz",
    "tempemail.co.za", "tempemail.com", "tempemail.net",
    "tempinbox.co.uk", "tempinbox.com", "tempmail.de",
    "tempmail.eu", "tempmail.it", "tempmail.us",
    "tempmail2.com", "tempmaildemo.com", "tempmailer.com",
    "tempmailer.de", "tempomail.fr", "temporaryemail.net",
    "temporaryemail.us", "temporaryforwarding.com",
    "temporaryinbox.com", "temporarymailaddress.com",
    "tempsky.com", "tempthe.net", "tempymail.com",
    "thanksnospam.info", "thecloudindex.com",
    "thenullemail.com", "thisisnotmyrealemail.com",
    "throam.com", "throwam.com", "throwam.net",
    "throwaway.email", "throwaymail.com", "tilien.com",
    "tittbit.in", "tmailinator.com", "toiea.com",
    "tradermail.info", "trash-amil.com", "trash-mail.at",
    "trash-mail.cf", "trash-mail.com", "trash-mail.de",
    "trash-mail.ga", "trash-mail.gq", "trash-mail.io",
    "trash-mail.ml", "trash-mail.tk", "trashemail.de",
    "trashimail.de", "trashmail.at", "trashmail.com",
    "trashmail.io", "trashmail.me", "trashmail.net",
    "trashmail.org", "trashmail.xyz", "trashmailer.com",
    "trashspam.com", "trayna.com", "trbvm.com",
    "treemail.de", "trollproject.com", "tropicalbass.info",
    "trout.addressfinder.net", "trv6.com", "tunxis.info",
    "turual.com", "twinmail.de", "tyldd.com",
    "uggsrock.com", "umail.net", "unmail.ru",
    "upliftnow.com", "uplipht.com", "uroid.com",
    "us.af", "uyhip.com", "venompen.com",
    "veryrealemail.com", "viditag.com", "viewcastmedia.com",
    "viewcastmedia.net", "viewcastmedia.org",
    "viralplays.com", "vkcode.ru", "vomoto.com",
    "votiputox.org", "vpn.st", "vsimcard.com",
    "vubby.com", "walala.org", "walkmail.net",
    "walkmail.ru", "webemail.me", "weg-werf-email.de",
    "weggam.com", "wegwerf-email.at", "wegwerf-email.de",
    "wegwerf-email.net", "wegwerf-email.org",
    "wegwerfadresse.de", "wegwerfmail.de", "wegwerfmail.net",
    "wegwerfmail.org", "wilemail.com", "willhackforfood.biz",
    "willselfdestruct.com", "winemaven.info",
    "wronghead.com", "wuzup.net", "wuzupmail.net",
    "www.e4ward.com", "www.mailinator.com", "wwwnew.eu",
    "xagloo.com", "xemaps.com", "xents.com", "xmaily.com",
    "xoxy.net", "xwaretech.com", "xwaretech.info",
    "xwaretech.net", "xww.ro", "xyz.am",
    "y7mail.com", "yahomail.top", "yapped.net",
    "yeah.net", "yep.it", "yogamaven.com",
    "yopmail.com", "yopmail.fr", "yopmail.gq",
    "yopmail.net", "youmail.ga", "yourdomain.com",
    "yourspamgoeshere.com", "ypmail.webarnak.fr.eu.org",
    "yuurok.com", "z1p.biz", "za.com", "zehnminuten.de",
    "zehnminutenmail.de", "zetmail.com", "zippymail.info",
    "zoaxe.com", "zoemail.com", "zoemail.net",
    "zoemail.org", "zomg.info", "zxcv.com", "zxcvbnm.com",
    "zzz.com",
    # --- extra burner/alias services ---
    "mailsac.com", "spamgourmet.com", "notmailinator.com",
    "spamoff.de", "harakirimail.com", "spam.la", "trashmail.com",
    "discardmail.com", "mailnull.com", "safetypost.de",
    "throwam.com", "binkmail.com", "bobmail.info", "chammy.info",
    "devnullmail.com", "divad.ga", "dudmail.com", "durandinterstellar.com",
    "easytrashmail.com", "ephemail.net", "explodemail.com",
    "extra.com", "eyepaste.com", "fismail.com", "freemail.ms",
    "ftpinc.ca", "friscaa.com", "gemq.com",
    "haltospam.com", "hezll.com", "hidebox.org", "hidemail.de",
    "hinote.com", "hostguru.info", "hotpop.com", "iheartspam.org",
    "inoutmail.de", "inoutmail.eu", "inoutmail.info", "inoutmail.net",
    "internet-e-mail.de", "internet-mail.de", "internetemails.net",
    "internetemails.org", "junk1.tk", "kasmail.com", "killmail.com",
    "knol-power.nl", "lackmail.ru", "lacto.com",
    "link2mail.net", "littleapple.com", "litedrop.com",
    "lol.ovpn.to", "lookugly.com",
    "maildx.com", "mailguard.me", "mailme.lv",
    "mailnew.com", "mailquack.com", "mailrock.biz",
    "mailshell.com", "mailtv.tv", "mailzilla.com",
    "mbx.cc", "mierdamail.com", "mintemail.com",
    "mycleaninbox.net", "mypartyclip.de",
    "nezdiro.org", "noblepioneer.com",
    "noclickemail.com", "nospam.ze.tc", "nowmymail.com",
    "notsharingmy.info", "objectmail.com",
    "one-time.email", "onewaymail.com",
    "pookmail.com", "postalmail.biz", "privacy.net",
    "proxymail.eu", "rejectmail.com",
    "safetymail.info", "scatmail.com",
    "spoofmail.de", "stop-my-spam.com",
    "supermailer.jp", "svk.jp",
    "tempalias.com", "tempe-mail.com",
    "tempmaildemo.com", "tempsky.com",
    "throwaway.email", "tilien.com",
    "trout.addressfinder.net", "tunxis.info",
    "uggsrock.com", "upliftnow.com", "uroid.com",
    "walkmail.ru", "yuurok.com",
    "zehnminutenmail.de", "zoaxe.com",
})

# ---------------------------------------------------------------------------
# Top-50 most commonly used / easily guessable passwords to block outright.
# ---------------------------------------------------------------------------
_COMMON_PASSWORDS: frozenset[str] = frozenset({
    "password", "password1", "password123", "password1234", "password12345",
    "123456789", "1234567890", "12345678901", "123456789012",
    "qwerty123", "qwerty1234", "qwertyuiop", "letmein", "letmein1",
    "iloveyou", "iloveyou1", "monkey123", "dragon123",
    "master123", "abc123456", "trustno1", "admin1234",
    "welcome1", "welcome123", "football1", "baseball1",
    "sunshine1", "shadow123", "superman1", "batman1234",
    "mustang1", "michael1", "jessica1", "charlie1",
    "jordan123", "harley123", "ranger123",
    "passw0rd", "p@ssword", "p@ssw0rd", "p@55word",
    "admin@123", "admin1234", "root1234",
    "qwerty!123", "qwerty@123",
    "changeme1", "changeme!", "changeme123",
})


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=14, max_length=128)

    @field_validator("email")
    @classmethod
    def email_not_disposable(cls, value: str) -> str:
        domain = value.split("@", 1)[-1].lower().strip()
        if domain in _DISPOSABLE_DOMAINS:
            raise ValueError(
                "Disposable or temporary email addresses are not permitted. "
                "Please use a valid institutional or personal email provider."
            )
        if "." not in domain:
            raise ValueError("Email domain must be a fully qualified domain name.")
        return value.lower().strip()

    @field_validator("password")
    @classmethod
    def password_strength(cls, value: str) -> str:
        errors: list[str] = []
        if not re.search(r"[A-Z]", value):
            errors.append("at least one uppercase letter (A-Z)")
        if not re.search(r"[a-z]", value):
            errors.append("at least one lowercase letter (a-z)")
        if not re.search(r"\d", value):
            errors.append("at least one digit (0-9)")
        if not re.search(r"[!@#$%^&*()\-_=+\[\]{};:'\",.<>?/\\|`~]", value):
            errors.append("at least one special character (!@#$%^&* etc.)")
        if re.search(r"(.)\1{3,}", value):
            errors.append("no more than 3 consecutive identical characters")
        if errors:
            raise ValueError("Password must contain: " + "; ".join(errors))
        if value.lower() in _COMMON_PASSWORDS:
            raise ValueError(
                "This password is too common and easily guessable. "
                "Please choose a more unique password."
            )
        return value

    @model_validator(mode="after")
    def password_not_contain_email(self) -> "RegisterRequest":
        """Prevent passwords that embed the user's own email local-part."""
        email_local = self.email.split("@")[0].lower()
        if len(email_local) >= 4 and email_local in self.password.lower():
            raise ValueError(
                "Password must not contain your email address or username."
            )
        return self


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class HandshakeRequest(BaseModel):
    x25519_public_key: str
    ml_kem_public_key: str | None = None
    client_nonce: str


class UserSettingsRequest(BaseModel):
    """Partial user preference update — all fields optional (PATCH semantics)."""
    beginner_mode: bool | None = None


class OrderRequest(BaseModel):
    asset: str = Field(min_length=1, max_length=20)  # raised to 20 to accommodate e.g. RELIANCE.NS
    side: Literal["buy", "sell"]
    quantity: float = Field(gt=0, le=1_000_000)
    order_type: Literal["market", "limit", "stop", "stop_limit"] = "market"
    limit_price: float | None = Field(default=None, gt=0)
    stop_price: float | None = Field(default=None, gt=0)
    time_in_force: Literal["day", "gtc", "ioc"] = "day"
    # Client-provided values are mandatory in production. Development may use
    # server attestation so the paper-trading UI remains usable.
    order_id: str | None = Field(default=None, min_length=8, max_length=128)
    timestamp: int | None = None
    expires_at: int | None = None
    nonce: str | None = Field(default=None, min_length=16, max_length=128)
    key_id: str | None = Field(default=None, min_length=8, max_length=128)
    signature: str | None = Field(default=None, min_length=16, max_length=8192)

    @field_validator("asset")
    @classmethod
    def normalized_asset(cls, value: str) -> str:
        value = value.strip().upper()
        # Allow A-Z, digits, dots (e.g. RELIANCE.NS, 7203.T), hyphens (BTC-USD)
        if not re.fullmatch(r"[A-Z0-9.\-]{1,20}", value):
            raise ValueError("asset must be a valid ticker symbol (letters, digits, '.', '-')")
        return value


class KillSwitchRequest(BaseModel):
    """A switch to set or clear. Only one that an order is checked against is
    valid, as a switch that stops nothing would be taken for a halt."""
    model_config = ConfigDict(extra="forbid")
    scope: Literal["global", "user", "asset", "deployment"] = "global"
    identifier: str | None = None       # no user's: the caller
    enabled: StrictBool = True

    @model_validator(mode="after")
    def names_what_it_stops(self):
        if self.scope == "global" and self.identifier is not None:
            raise ValueError("a global switch stops everything; it takes no identifier")
        if self.scope == "asset":
            if self.identifier is None:
                raise ValueError("identifier must name the asset to stop")
            self.identifier = OrderRequest.normalized_asset(self.identifier)
        if self.scope == "deployment" and not self.identifier:
            raise ValueError("identifier must name the deployment to stop")
        return self


# Whether the paper account can hold it is for the route to check
# (fx_rates.currency): research code imports this module, and must not reach
# exchange rates through it (tests/test_research_boundary.py).
CurrencyCode = Annotated[str, Field(pattern=r"^[A-Za-z]{3}$")]


class PaperAccountSettings(BaseModel):
    """What is given changes, the rest stays. ``fx_spread`` is a fraction
    (0.0003 is 0.03%); null goes back to the server's own."""
    model_config = ConfigDict(extra="forbid")
    home_currency: CurrencyCode = "USD"
    after_sale: Literal["keep", "convert"] = "keep"
    fx_spread: Decimal | None = Field(default=None, ge=0, le=Decimal("0.05"), decimal_places=6)


class ConversionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    from_currency: CurrencyCode
    to_currency: CurrencyCode
    amount: Decimal = Field(gt=0, le=1_000_000_000_000, decimal_places=6)

    @model_validator(mode="after")
    def two_currencies(self):
        if self.from_currency == self.to_currency:
            raise ValueError("from_currency and to_currency must differ")
        return self


class SigningKeyRequest(BaseModel):
    """A public key made on the user's device (services/signing_keys.py)."""
    model_config = ConfigDict(extra="forbid")
    public_key: str = Field(min_length=1, max_length=4096)
    label: str = Field(min_length=1, max_length=80)
    timestamp: int
    signature: str = Field(min_length=1, max_length=8192)
    password: str = Field(min_length=1, max_length=1024)

    @field_validator("label")
    @classmethod
    def printable(cls, value: str) -> str:
        value = value.strip()
        if not value or not value.isprintable():
            raise ValueError("label must be printable text")
        return value


class RotateKeysRequest(BaseModel):
    algorithm: str = "ML-DSA-65"
    reason: str = "scheduled_rotation"


class StrategyRequest(BaseModel):
    name: str = Field(min_length=3, max_length=80)
    asset: str = Field(min_length=1, max_length=20)
    fast_window: int = Field(default=20, ge=2, le=100)
    slow_window: int = Field(default=50, ge=5, le=250)

    @field_validator("asset")
    @classmethod
    def normalized_strategy_asset(cls, value: str) -> str:
        return OrderRequest.normalized_asset(value)

    @field_validator("slow_window")
    @classmethod
    def valid_windows(cls, value: int, info) -> int:
        if "fast_window" in info.data and value <= info.data["fast_window"]:
            raise ValueError("slow_window must be larger than fast_window")
        return value


DATASET_MAX_INPUTS = 10


class MarketDataRequest(BaseModel):
    """A research request that reads prices. With ``dataset_ids`` it runs on
    those frozen datasets (ones the user holds); without, on a snapshot taken
    when it runs (services/market_data.py). Either way the result names the
    datasets it used."""
    dataset_ids: list[str] | None = Field(default=None, min_length=1, max_length=DATASET_MAX_INPUTS)

    @field_validator("dataset_ids")
    @classmethod
    def valid_dataset_ids(cls, value: list[str] | None) -> list[str] | None:
        from .services.dataset_format import DATASET_ID

        if value is None:
            return None
        bad = [v for v in value if not DATASET_ID.fullmatch(v)]
        if bad:
            raise ValueError(f"not a dataset id: {bad[0][:80]!r}")
        if len(set(value)) != len(value):
            raise ValueError("dataset_ids must be distinct")
        return value


class BacktestRequest(MarketDataRequest):
    asset: str = Field(min_length=1, max_length=20)
    fast_window: int = Field(default=20, ge=2, le=100)
    slow_window: int = Field(default=50, ge=5, le=250)
    period: str = "1y"

    @field_validator("asset")
    @classmethod
    def normalized_backtest_asset(cls, value: str) -> str:
        return OrderRequest.normalized_asset(value)

    @field_validator("slow_window")
    @classmethod
    def backtest_valid_windows(cls, value: int, info) -> int:
        """slow_window must exceed fast_window -- identical rule as StrategyRequest."""
        if "fast_window" in info.data and value <= info.data["fast_window"]:
            raise ValueError("slow_window must be larger than fast_window")
        return value

    @field_validator("period")
    @classmethod
    def valid_period(cls, value: str) -> str:
        if value not in {"6mo", "1y", "2y", "5y"}:
            raise ValueError("period must be one of 6mo, 1y, 2y, 5y")
        return value


# ---------------------------------------------------------------------------
# Advanced Research Schemas (Phase 1)
# ---------------------------------------------------------------------------

class AdvancedBacktestRequest(MarketDataRequest):
    """Request for the advanced backtesting engine with execution costs."""
    assets: list[str] = Field(default=["AAPL"], min_length=1, max_length=10)
    period: str = Field(default="2y")
    initial_capital: float = Field(default=100_000, ge=1_000, le=100_000_000)
    strategy_type: str = Field(default="ma_crossover")
    fast_window: int = Field(default=20, ge=2, le=100)
    slow_window: int = Field(default=50, ge=5, le=250)
    # Execution model
    execution_preset: Literal["zero_cost", "retail", "institutional"] = "retail"
    allow_short_selling: bool = False
    # Position sizing
    sizing_method: str = Field(default="fixed_fractional")
    risk_per_trade: float = Field(default=0.02, ge=0.001, le=0.5)
    max_position_pct: float = Field(default=0.20, ge=0.01, le=1.0)
    max_leverage: float = Field(default=1.0, ge=0.1, le=5.0)
    benchmark: str = Field(default="SPY", max_length=20)

    @field_validator("assets")
    @classmethod
    def normalized_assets(cls, value: list[str]) -> list[str]:
        return [v.strip().upper() for v in value]

    @field_validator("period")
    @classmethod
    def valid_adv_period(cls, value: str) -> str:
        if value not in {"6mo", "1y", "2y", "3y", "5y"}:
            raise ValueError("period must be one of 6mo, 1y, 2y, 3y, 5y")
        return value

    @field_validator("strategy_type")
    @classmethod
    def valid_strategy(cls, value: str) -> str:
        allowed = {"ma_crossover", "sba_signal", "momentum", "mean_reversion"}
        if value not in allowed:
            raise ValueError(f"strategy_type must be one of {allowed}")
        return value

    @field_validator("sizing_method")
    @classmethod
    def valid_sizing(cls, value: str) -> str:
        allowed = {"fixed_fractional", "volatility_target", "kelly", "equal_weight"}
        if value not in allowed:
            raise ValueError(f"sizing_method must be one of {allowed}")
        return value


class WalkForwardRequest(MarketDataRequest):
    """Request for walk-forward validation."""
    assets: list[str] = Field(default=["AAPL"], min_length=1, max_length=5)
    window_type: Literal["rolling", "expanding"] = "rolling"
    train_years: int = Field(default=2, ge=1, le=5)
    test_years: int = Field(default=1, ge=1, le=3)
    total_years: int = Field(default=5, ge=3, le=10)
    fast_window: int = Field(default=20, ge=2, le=100)
    slow_window: int = Field(default=50, ge=5, le=250)
    optimize_parameters: bool = True
    execution_preset: Literal["zero_cost", "retail", "institutional"] = "retail"

    @field_validator("assets")
    @classmethod
    def normalized_wf_assets(cls, value: list[str]) -> list[str]:
        return [v.strip().upper() for v in value]


# About 40 years of daily returns. At this length and the largest bootstrap
# and permutation counts the tests take ~30 s on a worker.
STAT_TEST_MAX_RETURNS = 10_000


class StatTestRequest(BaseModel):
    """Request for statistical testing on strategy returns."""
    # Can provide returns directly or reference a backtest ID
    backtest_id: str | None = None
    # Or provide raw returns
    returns: list[FiniteFloat] | None = Field(default=None, max_length=STAT_TEST_MAX_RETURNS)
    n_strategies_tested: int = Field(default=1, ge=1, le=10_000)
    # Research family returned by the backtest that produced these returns;
    # the server then counts at least every trial it ran for that family.
    trial_family: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    n_bootstrap: int = Field(default=10_000, ge=100, le=100_000)
    n_permutations: int = Field(default=10_000, ge=100, le=100_000)


class StatTestJob(BaseModel):
    """A queued statistical test: returns and trial count resolved by the API."""
    returns: list[FiniteFloat] = Field(min_length=5, max_length=STAT_TEST_MAX_RETURNS)
    n_trials: int = Field(ge=1)
    declared: int = Field(ge=1)
    server_counted: int = Field(ge=0)
    trial_family: str | None = None
    n_bootstrap: int = Field(ge=100, le=100_000)
    n_permutations: int = Field(ge=100, le=100_000)


class ExperimentJob(BaseModel):
    """A queued experiment run, validation or replay: the experiment's
    stored inputs, and whether the strategy is to be executed on them."""
    experiment_id: str
    strategy_id: str
    dataset: Any = None
    parameters: dict = Field(default_factory=dict)
    random_seed: int
    execute: bool
    # Replay only: the input verification the API already did.
    verification: dict | None = None


DATASET_EARLIEST_START = dt.date(1950, 1, 1)
DATASET_MAX_SYMBOLS = 20


class DatasetSnapshotRequest(BaseModel):
    """Freeze daily bars of ``symbols`` from ``start`` (inclusive) to ``end``
    (exclusive) as content-addressed datasets (services/dataset_providers.py).
    Sessions still open when the job runs are left out."""
    symbols: list[str] = Field(min_length=1, max_length=DATASET_MAX_SYMBOLS)
    start: dt.date
    end: dt.date

    @field_validator("symbols")
    @classmethod
    def valid_symbols(cls, value: list[str]) -> list[str]:
        from .services.dataset_providers import SYMBOL

        symbols = [v.strip().upper() for v in value]
        bad = [s for s in symbols if not SYMBOL.fullmatch(s)]
        if bad:
            raise ValueError(f"not a ticker symbol: {bad[0][:24]!r}")
        if len(set(symbols)) != len(symbols):
            raise ValueError("symbols must be distinct")
        return symbols

    @model_validator(mode="after")
    def valid_range(self):
        if self.start >= self.end:
            raise ValueError("start must be before end")
        if self.start < DATASET_EARLIEST_START:
            raise ValueError(f"start must be on or after {DATASET_EARLIEST_START.isoformat()}")
        # end is exclusive: tomorrow (UTC) includes every completed session.
        latest = dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=1)
        if self.end > latest:
            raise ValueError(f"end must be on or before {latest.isoformat()}")
        return self


class StrategyRegisterRequest(BaseModel):
    """A strategy spec to register (DSL v1, services/strategy_spec.py, which
    validates it), and optionally a tag to give the version."""
    spec: dict[str, Any]
    tag: str | None = None


class StrategyTagRequest(BaseModel):
    """A tag for one of the caller's strategy versions (strategy_registry.tag
    checks it)."""
    label: str


class ProposalAcceptRequest(BaseModel):
    """What a person chooses when they accept a model's proposal: every part
    of the spec but the signal and ``allow_short``, which come from the
    proposal and cannot be given here.

    The universe is checked here, since it names the family a refused spec is
    counted in. The rest is checked only by the DSL when the spec is whole
    (services/proposal_acceptance.py), so a choice it refuses is a refused
    click that counts, not an invalid request that does not."""
    model_config = ConfigDict(extra="forbid")
    universe: dict[str, Any]
    sizing: Any
    cost_model: Any
    leverage_limit_bps: Any
    risk_limits: Any

    @field_validator("universe")
    @classmethod
    def valid_universe(cls, value: dict[str, Any]) -> dict[str, Any]:
        from pydantic import ValidationError

        from .services.strategy_spec import Universe

        try:
            return Universe.model_validate(value).model_dump(mode="python")
        except ValidationError as exc:
            raise ValueError("; ".join(f"{'.'.join(map(str, e['loc'])) or 'universe'}: {e['msg']}"
                                       for e in exc.errors(include_url=False))) from None


class ResearchPipelineRequest(BaseModel):
    """A research pipeline to open: its name and the number of jobs it may
    ever queue (research_pipelines.create checks both)."""
    model_config = {"extra": "forbid"}
    name: str
    max_jobs: int


SWEEP_MAX_KEYS = 4
SWEEP_MAX_VALUES = 50
# Grid points per sweep. The MinBTL cap and the pipeline's budget usually
# bound a sweep well below this; it bounds the work done before they apply.
SWEEP_MAX_CANDIDATES = 500


class ResearchSweepRequest(MarketDataRequest):
    """Expand one of the caller's strategy versions (by id or tag) over a grid
    of its signal parameters, and backtest every candidate on these frozen
    datasets over the trailing ``period`` (research_sweeps.create)."""
    model_config = {"extra": "forbid"}
    strategy: str = Field(min_length=1, max_length=96)
    grid: dict[str, list[int]]
    period: str = "2y"
    initial_capital: float = Field(default=100_000.0, ge=1000.0, le=100_000_000.0)
    # A sweep's candidates all read the same frozen data.
    dataset_ids: list[str] = Field(min_length=1, max_length=DATASET_MAX_INPUTS)

    @field_validator("period")
    @classmethod
    def valid_period(cls, value: str) -> str:
        return _trailing_period(value)

    @field_validator("grid", mode="before")
    @classmethod
    def strict_grid(cls, value: Any) -> Any:
        # Integers only: 2.0, "2" and True are refused, as in a spec.
        if isinstance(value, dict):
            for values in value.values():
                if isinstance(values, list) and any(isinstance(v, bool) or not isinstance(v, int) for v in values):
                    raise ValueError("grid values are whole numbers")
        return value

    @field_validator("grid")
    @classmethod
    def valid_grid(cls, value: dict[str, list[int]]) -> dict[str, list[int]]:
        if not 1 <= len(value) <= SWEEP_MAX_KEYS:
            raise ValueError(f"a grid varies 1 to {SWEEP_MAX_KEYS} parameters")
        points = 1
        for key, values in value.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", key):
                raise ValueError(f"not a parameter name: {key[:40]!r}")
            if not 1 <= len(values) <= SWEEP_MAX_VALUES:
                raise ValueError(f"{key} takes 1 to {SWEEP_MAX_VALUES} values")
            if len(set(values)) != len(values):
                raise ValueError(f"{key}'s values must be distinct")
            points *= len(values)
        if points > SWEEP_MAX_CANDIDATES:
            raise ValueError(f"the grid has {points} points; a sweep has at most {SWEEP_MAX_CANDIDATES}")
        return value


def _trailing_period(value: str) -> str:
    from .services.market_data import PERIOD

    if not isinstance(value, str) or not PERIOD.fullmatch(value):
        raise ValueError("period is 1 to 99 months or years, such as 6mo or 2y")
    return value


class StrategyBacktestRequest(MarketDataRequest):
    """Backtest one of the caller's strategy versions, named by its id or by
    one of their tags (resolved to the id when the job is queued), over the
    trailing ``period`` of its universe's data."""
    strategy: str = Field(min_length=1, max_length=96)
    period: str = "2y"
    initial_capital: float = Field(default=100_000.0, ge=1000.0, le=100_000_000.0)

    @field_validator("period")
    @classmethod
    def valid_period(cls, value: str) -> str:
        return _trailing_period(value)


class StrategyBacktestJob(MarketDataRequest):
    """A queued strategy backtest, with the version id the API resolved."""
    strategy_version_id: str
    period: str
    initial_capital: float = Field(ge=1000.0, le=100_000_000.0)

    @field_validator("period")
    @classmethod
    def valid_period(cls, value: str) -> str:
        return _trailing_period(value)

    @field_validator("strategy_version_id")
    @classmethod
    def valid_version_id(cls, value: str) -> str:
        from .services.strategy_spec import STRATEGY_VERSION_ID

        if not STRATEGY_VERSION_ID.fullmatch(value):
            raise ValueError("not a strategy version id")
        return value


class ValidationMatrixRequest(BaseModel):
    """Build the trial matrix for one of the caller's strategy evaluations,
    named by the job that recorded it, with the period and initial capital
    that run used (the evaluation keeps only their hash)."""
    evaluation: str = Field(min_length=1, max_length=64)
    period: str
    initial_capital: float = Field(ge=1000.0, le=100_000_000.0)

    @field_validator("period")
    @classmethod
    def valid_period(cls, value: str) -> str:
        return _trailing_period(value)


class ValidationMatrixJob(ValidationMatrixRequest, MarketDataRequest):
    """A queued validation matrix, on the datasets the evaluation read
    (required: it never takes a fresh snapshot)."""
    dataset_ids: list[str] = Field(min_length=1, max_length=DATASET_MAX_INPUTS)


class StrategyValidationRequest(ValidationMatrixRequest):
    """Validate one of the caller's strategy evaluations against the
    validation policy, named as for its trial matrix."""


class StrategyValidationJob(ValidationMatrixJob):
    """A queued strategy validation: its trial matrix's job, judged by the
    worker against the validation policy."""


class FinalEvaluationJob(BaseModel):
    """A queued holdout evaluation (services/holdout_evaluation.py), which
    only an operator queues: the passing verdict it grades, named by the job
    that recorded it, with the period and initial capital its evaluation ran
    with (the evaluation keeps only their hash). The datasets are the
    evaluation's own."""
    validation: str = Field(min_length=1, max_length=64)
    period: str
    initial_capital: float = Field(ge=1000.0, le=100_000_000.0)

    @field_validator("period")
    @classmethod
    def valid_period(cls, value: str) -> str:
        return _trailing_period(value)


class StrategyApprovalRequest(BaseModel):
    """A person's approval of a validated strategy version
    (services/strategy_approvals.py), named by the holdout evaluation that
    graded it: the job of a passing grade of the caller's, which names the
    passing verdict and the version."""
    model_config = ConfigDict(extra="forbid")

    holdout_evaluation: str = Field(min_length=1, max_length=64)


class CanaryRequestBody(BaseModel):
    """What a user asks for when they ask for a canary
    (services/canary_start.py): the most one buy may be worth, in the
    currency the strategy's prices are paid in, the most orders in a session
    and the most days it may run."""
    model_config = ConfigDict(extra="forbid")

    max_buy_value: Decimal = Field(gt=0, le=100_000_000, max_digits=15, decimal_places=6)
    max_orders_per_session: int = Field(ge=1, le=50)
    days: int = Field(ge=1, le=90)


class CanaryDecisionBody(BaseModel):
    """An operator's answer to a request."""
    model_config = ConfigDict(extra="forbid")

    approved: StrictBool


class CanaryStartBody(BaseModel):
    """The mandate a user signed to start a canary: the text that the
    request's terms gave, and the signature of one of the user's keys over it."""
    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=2, max_length=4096)
    key_id: str = Field(min_length=8, max_length=128)
    signature: str = Field(min_length=16, max_length=8192)


class StrategyDeploymentRequest(BaseModel):
    """A person's start of an approved strategy version
    (services/strategy_deployments.py), named by the approval in force for
    it, with the period and initial capital the approved version was
    validated with (its evaluation keeps only their hash), which its
    sessions run with. A canary is started from a running one
    (CanaryStartBody)."""
    model_config = ConfigDict(extra="forbid")

    approval_id: str = Field(min_length=1, max_length=64)
    mode: Literal["shadow"] = "shadow"
    period: str
    initial_capital: float = Field(ge=1000.0, le=100_000_000.0)

    @field_validator("period")
    @classmethod
    def valid_period(cls, value: str) -> str:
        return _trailing_period(value)


class ShadowSessionJob(BaseModel):
    """A queued shadow session (services/shadow_runs.py), which only the
    runtime's scheduler queues: the started deployment it runs and the
    session it acts on, whose bar it reads. A deployment's first session may
    leave ``as_of`` out: the runtime then takes the newest session it can
    still act on in time. Everything else is read from the deployment when
    the job runs."""
    model_config = ConfigDict(extra="forbid")

    deployment_id: str = Field(min_length=1, max_length=64)
    as_of: dt.date | None = None


# ---------------------------------------------------------------------------
# Phase 2: Alpha Research & Factor Modeling Schemas
# ---------------------------------------------------------------------------

class AlphaResearchRequest(MarketDataRequest):
    """Request for the alpha research pipeline."""
    assets: list[str] = Field(default=["AAPL", "MSFT", "GOOGL", "NVDA", "JPM"],
                               min_length=4, max_length=50)
    period: str = Field(default="2y")
    signal_type: str = Field(default="momentum")
    max_horizon: int = Field(default=20, ge=1, le=60)

    @field_validator("assets")
    @classmethod
    def norm_alpha_assets(cls, v: list[str]) -> list[str]:
        return [x.strip().upper() for x in v]

    @field_validator("period")
    @classmethod
    def valid_alpha_period(cls, v: str) -> str:
        if v not in {"1y", "2y", "3y", "5y"}:
            raise ValueError("period must be one of 1y, 2y, 3y, 5y")
        return v

    @field_validator("signal_type")
    @classmethod
    def valid_signal(cls, v: str) -> str:
        if v not in {"momentum", "reversal", "volatility", "quality", "sba"}:
            raise ValueError("signal_type must be one of momentum, reversal, volatility, quality, sba")
        return v


class FactorModelRequest(MarketDataRequest):
    """Request for Fama-MacBeth factor model."""
    assets: list[str] = Field(default=["AAPL", "MSFT", "GOOGL", "NVDA", "JPM",
                                        "BAC", "XOM", "JNJ", "AMZN", "META"],
                               min_length=8, max_length=50)
    period: str = Field(default="3y")
    factors: list[str] = Field(default=["momentum", "reversal", "volatility",
                                          "low_volatility", "quality"])
    newey_west_lags: int = Field(default=4, ge=1, le=20)

    @field_validator("assets")
    @classmethod
    def norm_fm_assets(cls, v: list[str]) -> list[str]:
        return [x.strip().upper() for x in v]

    @field_validator("period")
    @classmethod
    def valid_fm_period(cls, v: str) -> str:
        if v not in {"2y", "3y", "5y"}:
            raise ValueError("period must be one of 2y, 3y, 5y")
        return v


class CorrelationRequest(MarketDataRequest):
    """Request for multi-method correlation analysis."""
    assets: list[str] = Field(default=["AAPL", "MSFT", "GOOGL", "NVDA", "JPM",
                                        "BAC", "XOM", "JNJ", "AMZN", "META"],
                               min_length=4, max_length=50)
    period: str = Field(default="2y")
    ewma_halflife: float = Field(default=60.0, ge=5.0, le=250.0)
    pca_components: int | None = Field(default=None, ge=1, le=20)

    @field_validator("assets")
    @classmethod
    def norm_corr_assets(cls, v: list[str]) -> list[str]:
        return [x.strip().upper() for x in v]

    @field_validator("period")
    @classmethod
    def valid_corr_period(cls, v: str) -> str:
        if v not in {"1y", "2y", "3y", "5y"}:
            raise ValueError("period must be one of 1y, 2y, 3y, 5y")
        return v


class PortfolioOptRequest(MarketDataRequest):
    """Request for multi-method portfolio optimisation."""
    assets: list[str] = Field(default=["AAPL", "MSFT", "GOOGL", "NVDA", "JPM",
                                        "BAC", "XOM", "JNJ", "AMZN", "META"],
                               min_length=4, max_length=50)
    period: str = Field(default="2y")
    covariance_method: Literal["pearson", "ledoit_wolf", "oas", "ewma"] = "ledoit_wolf"
    long_only: bool = True
    max_weight: float = Field(default=0.40, ge=0.01, le=1.0)
    min_weight: float = Field(default=0.0, ge=0.0, le=0.20)
    risk_free_rate: float = Field(default=0.05, ge=0.0, le=0.20)
    include_sba: bool = False

    @field_validator("assets")
    @classmethod
    def norm_opt_assets(cls, v: list[str]) -> list[str]:
        return [x.strip().upper() for x in v]

    @field_validator("period")
    @classmethod
    def valid_opt_period(cls, v: str) -> str:
        if v not in {"1y", "2y", "3y", "5y"}:
            raise ValueError("period must be one of 1y, 2y, 3y, 5y")
        return v


class ApiKeyRequest(BaseModel):
    name: str = Field(min_length=3, max_length=80)
    scopes: list[str] = Field(default_factory=lambda: ["read"])

    @field_validator("scopes")
    @classmethod
    def valid_scopes(cls, value: list[str]) -> list[str]:
        allowed = {"read", "trade"}
        scopes = sorted(set(value))
        if not scopes or not set(scopes).issubset(allowed):
            raise ValueError("scopes must be read and/or trade")
        return scopes


class WebhookRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2048)
    event_types: list[str] = Field(default_factory=lambda: ["order.filled", "key.rotated"])

    @field_validator("url")
    @classmethod
    def safe_webhook_url(cls, value: str) -> str:
        from urllib.parse import urlparse
        parsed = urlparse(value)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("webhook URL must be an absolute HTTPS URL without credentials")
        return value

    @field_validator("event_types")
    @classmethod
    def valid_event_types(cls, value: list[str]) -> list[str]:
        allowed = {"order.filled", "order.rejected", "order.cancelled", "key.rotated"}
        events = sorted(set(value))
        if not events or not set(events).issubset(allowed):
            raise ValueError("unsupported webhook event type")
        return events


# ---------------------------------------------------------------------------
# Phase 3: Trading Engine & Microstructure Schemas
# ---------------------------------------------------------------------------

class EventBacktestRequest(MarketDataRequest):
    """Event-driven backtest with realistic execution."""
    assets: list[str] = Field(default=["AAPL", "MSFT", "GOOGL"], min_length=1, max_length=10)
    period: str = Field(default="2y")
    strategy: Literal["ma_crossover", "momentum", "mean_reversion"] = "ma_crossover"
    cost_model: Literal["zero_cost", "retail", "institutional"] = "retail"
    sizing_method: Literal["fixed_fractional", "volatility_target"] = "fixed_fractional"
    allow_short: bool = False
    initial_capital: float = Field(default=100_000.0, ge=1000.0, le=100_000_000.0)
    fast_window: int = Field(default=20, ge=2, le=200)
    slow_window: int = Field(default=50, ge=5, le=500)

    @field_validator("assets")
    @classmethod
    def norm_eb_assets(cls, v: list[str]) -> list[str]:
        return [x.strip().upper() for x in v]

    @field_validator("period")
    @classmethod
    def valid_eb_period(cls, v: str) -> str:
        if v not in {"1y", "2y", "3y", "5y"}:
            raise ValueError("period must be one of 1y, 2y, 3y, 5y")
        return v


class RegimeDetectionRequest(MarketDataRequest):
    """Market regime detection (HMM + vol + trend)."""
    asset: str = Field(default="SPY", min_length=1, max_length=10)
    period: str = Field(default="3y")
    hmm_iters: int = Field(default=100, ge=10, le=500)

    @field_validator("asset")
    @classmethod
    def norm_regime_asset(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("period")
    @classmethod
    def valid_regime_period(cls, v: str) -> str:
        if v not in {"1y", "2y", "3y", "5y"}:
            raise ValueError("period must be one of 1y, 2y, 3y, 5y")
        return v


class NeutralStrategyRequest(MarketDataRequest):
    """Long/short equity and factor-neutral strategy."""
    assets: list[str] = Field(default=["AAPL", "MSFT", "GOOGL", "NVDA", "JPM",
                                        "BAC", "XOM", "JNJ", "AMZN", "META"],
                               min_length=6, max_length=50)
    period: str = Field(default="2y")
    signal_type: str = Field(default="momentum")
    n_long: int = Field(default=3, ge=1, le=20)
    n_short: int = Field(default=3, ge=1, le=20)
    vol_scale: bool = True
    target_vol: float = Field(default=0.10, ge=0.01, le=0.50)
    factor_neutral: bool = False

    @field_validator("assets")
    @classmethod
    def norm_ns_assets(cls, v: list[str]) -> list[str]:
        return [x.strip().upper() for x in v]

    @field_validator("period")
    @classmethod
    def valid_ns_period(cls, v: str) -> str:
        if v not in {"1y", "2y", "3y", "5y"}:
            raise ValueError("period must be one of 1y, 2y, 3y, 5y")
        return v


class PairsTradingRequest(MarketDataRequest):
    """Statistical arbitrage — pairs trading with cointegration."""
    asset_y: str = Field(default="GS", min_length=1, max_length=10)
    asset_x: str = Field(default="MS", min_length=1, max_length=10)
    period: str = Field(default="3y")
    entry_z: float = Field(default=2.0, ge=0.5, le=5.0)
    exit_z: float = Field(default=0.5, ge=0.0, le=3.0)
    use_kalman: bool = True

    @field_validator("asset_y", "asset_x")
    @classmethod
    def norm_pair_assets(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("period")
    @classmethod
    def valid_pair_period(cls, v: str) -> str:
        if v not in {"1y", "2y", "3y", "5y"}:
            raise ValueError("period must be one of 1y, 2y, 3y, 5y")
        return v


class LatencyBenchmarkRequest(MarketDataRequest):
    """Pipeline latency benchmark."""
    assets: list[str] = Field(default=["AAPL", "MSFT", "GOOGL", "NVDA", "JPM",
                                        "BAC", "XOM", "JNJ", "AMZN", "META"],
                               min_length=4, max_length=20)
    period: str = Field(default="2y")

    @field_validator("assets")
    @classmethod
    def norm_bench_assets(cls, v: list[str]) -> list[str]:
        return [x.strip().upper() for x in v]

    @field_validator("period")
    @classmethod
    def valid_bench_period(cls, v: str) -> str:
        if v not in {"1y", "2y", "3y"}:
            raise ValueError("period must be one of 1y, 2y, 3y")
        return v

    # Phase 4B: repeated-run percentile profiling
    n_runs: int = Field(default=20, ge=5, le=100,
                        description="Number of timed repetitions per stage for p50/p99 profiling")
    percentile_mode: bool = Field(default=False,
                                  description="If True, run percentile benchmark instead of single-shot")
    cpp_vs_python: bool = Field(default=True,
                                description="If True, include C++ vs Python kernel speedup comparison")


class ReportRequest(MarketDataRequest):
    """Phase 4D: Full research report generator.

    Runs the entire quant research pipeline and returns a structured
    7-section JSON report suitable for exporting or displaying in the UI.
    """
    assets: list[str] = Field(
        default=["AAPL", "MSFT", "GOOGL", "NVDA", "JPM",
                 "BAC", "XOM", "JNJ", "AMZN", "META"],
        min_length=1, max_length=20,
        description="Asset universe for the report"
    )
    period: str = Field(default="2y",
                        description="Historical data period")
    strategy_type: str = Field(default="momentum",
                               description="Signal type: momentum, reversal, volatility, quality, sba")
    include_walk_forward: bool = Field(default=True,
                                      description="Run walk-forward validation")
    include_factor_model: bool = Field(default=True,
                                      description="Run Fama-MacBeth factor model")
    include_regime: bool = Field(default=True,
                                description="Run HMM regime detection")

    @field_validator("assets")
    @classmethod
    def norm_report_assets(cls, v: list[str]) -> list[str]:
        return [x.strip().upper() for x in v]

    @field_validator("period")
    @classmethod
    def valid_report_period(cls, v: str) -> str:
        if v not in {"1y", "2y", "3y", "5y"}:
            raise ValueError("period must be one of 1y, 2y, 3y, 5y")
        return v

    @field_validator("strategy_type")
    @classmethod
    def valid_strategy_type(cls, v: str) -> str:
        valid = {"momentum", "reversal", "volatility", "quality", "sba"}
        if v not in valid:
            raise ValueError(f"strategy_type must be one of {valid}")
        return v



# ---------------------------------------------------------------------------
# Market microstructure / paper-exchange simulation
# ---------------------------------------------------------------------------

class OHLCVBar(BaseModel):
    timestamp: float
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(default=10_000, ge=0)

    @model_validator(mode="after")
    def consistent_range(self):
        if not self.low <= min(self.open, self.close) <= max(self.open, self.close) <= self.high:
            raise ValueError("bar must satisfy low <= open, close <= high")
        return self


class MicrostructureReplayRequest(BaseModel):
    bars: list[OHLCVBar] = Field(min_length=1, max_length=500)
    seed: int = 42
    events_per_bar: int = Field(default=50, ge=2, le=500)
    obi_threshold: float = Field(default=0.3, gt=0, lt=1)
    snapshot_interval: int = Field(default=10, ge=1, le=10_000)
    warmup_events: int = Field(default=50, ge=0)
    tick_size: float = Field(default=0.01, gt=0, le=100)
    # Closed-loop execution through the paper exchange
    execute: bool = False
    order_quantity: float = Field(default=100, gt=0, le=1_000_000)
    order_style: Literal["aggressive", "passive"] = "aggressive"
    cancel_after_events: int | None = Field(default=None, ge=1)
    latency_preset: str = "zero"

    @model_validator(mode="after")
    def bounded_work(self):
        if len(self.bars) * self.events_per_bar > 100_000:
            raise ValueError("bars x events_per_bar must not exceed 100,000 events")
        return self


class ExchangeSimulationRequest(BaseModel):
    """One paper order simulated against a synthetic L2 book.

    Starting cash is fixed server-side; unknown fields (e.g. ``initial_cash``)
    are rejected rather than silently ignored.
    """
    model_config = {"extra": "forbid"}

    symbol: str = Field(default="AAPL", min_length=1, max_length=20)
    side: str = "BUY"
    quantity: float = Field(default=1, gt=0, le=1_000_000)
    order_type: Literal["market", "limit", "stop", "stop_limit"] = "market"
    limit_price: float | None = Field(default=None, gt=0)
    stop_price: float | None = Field(default=None, gt=0)
    time_in_force: str = "GTC"
    seed: int = 42
    flow_events: int = Field(default=200, ge=0, le=5_000)
    latency_ms: float = Field(default=0, ge=0, le=10_000)
    tick_size: float | None = Field(default=None, gt=0, le=100)
    initial_position: float = Field(default=0, ge=0, le=1_000_000)

    @field_validator("symbol")
    @classmethod
    def normalized_symbol(cls, value: str) -> str:
        return OrderRequest.normalized_asset(value)

    @field_validator("side")
    @classmethod
    def valid_side(cls, value: str) -> str:
        value = value.upper()
        if value not in {"BUY", "SELL"}:
            raise ValueError("side must be BUY or SELL")
        return value

    @field_validator("time_in_force")
    @classmethod
    def valid_tif(cls, value: str) -> str:
        value = value.upper()
        if value not in {"DAY", "GTC", "IOC", "FOK"}:
            raise ValueError("time_in_force must be DAY, GTC, IOC or FOK")
        return value
