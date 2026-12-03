"""Plain-language research notes tied to specific indexed provisions."""
from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from core.schemas import Chunk, DocumentStatus, SourceType
from legal.references import document_key, provision_keys


@dataclass(frozen=True)
class ResearchNote:
    provisions: tuple[tuple[str, str], ...]
    intent: str
    answer: str
    allow_case_details: bool = False


NOTES = (
    ResearchNote((("ICA", "19"),),
                 r"(?=.*\b(?:contract|agreement)\b)(?=.*\b(?:deceiv\w*|misled|fraud)\b)(?=.*\b(?:cancel|set aside|voidable)\b)",
                 "**If fraud caused a party to consent, that party generally has the option to set the contract aside.** Section 19 of the Indian Contract Act also lets the affected party insist on performance and being put in the position they would have occupied if the representations were true. The provision has an ordinary-diligence exception for misrepresentation or fraudulent silence. Whether a particular contract can be set aside depends on the facts."),
    ResearchNote((("IR", "2"), ("RPWD", "20"), ("RPWD", "21")),
                 r"(?=.*\b(?:illness|ill.health|health issues?|disabilit\w*|medical condition)\b)(?=.*\b(?:dismiss\w*|fire\w*|terminat\w*|let go|lose.{0,15}job)\b)",
                 "**Whether the company can dismiss the employee depends on the reason and the employment protections that apply.** "
                 "Section 2(zh)(v) of the Industrial Relations Code excludes termination of a covered worker for continued ill-health from the definition of retrenchment. That exclusion alone does not make a dismissal lawful. "
                 "Section 20 of the Rights of Persons with Disabilities Act provides specific employment protections in government establishments, including for an employee who acquires a disability during service. Section 21 requires establishments to notify an equal opportunity policy. "
                 "Is this a private or government employer, in which state, and is the issue a temporary illness, a disability, or an inability to perform the job?",
                 allow_case_details=True),
    ResearchNote((("WAGES", ""), ("IR", ""), ("SSC", ""), ("OSH", "")),
                 r"\b(?:labou?r law|labou?r codes?)\b",
                 "**India’s central labour framework is organised around four codes.** The Code on Wages covers wages and related protections. The Industrial Relations Code deals with unions and industrial disputes. The Code on Social Security covers benefit frameworks. The Occupational Safety, Health and Working Conditions Code deals with workplace safety and conditions. "
                 "The four codes came into force on 21 November 2025. The applicable rules depend on the state, worker and establishment. Are you asking about wages, dismissal, safety or benefits?"),
    ResearchNote((("AIR", "22"), ("SWM", "2")),
                 r"\b(?:waste emissions?|emissions? from waste)\b",
                 "**The rule depends on whether you mean air emissions or waste handling.** Section 22 of the Air Act limits industrial-plant emissions in designated air pollution control areas to the standards set by the State Board. The Solid Waste Management Rules, 2026 apply to covered solid waste from 1 April 2026. Industrial and hazardous waste and several other streams have separate rules. What kind of facility or waste, and in which state?"),
    ResearchNote((("PCPNDT", "5"), ("PCPNDT", "6"), ("PCPNDT", "4")),
                 r"(?=.*\b(?:sex|gender)\b)(?=.*\b(?:prenatal|pre.natal|foetal|fetal|foetus|fetus|before birth|unborn|ultrasound)\b)",
                 "**The PCPNDT Act prohibits using prenatal tests to determine fetal sex and prohibits disclosing it.** Section 6 governs the testing ban and Section 5(2) governs disclosure. Section 4 allows testing for specified medical purposes subject to its conditions. The legal question is what someone did, such as seeking a prohibited test or disclosing the result. Mere awareness is a separate issue."),
    ResearchNote((("CONSTITUTION", "14"), ("CONSTITUTION", "15"), ("CONSTITUTION", "16"), ("CONSTITUTION", "37"), ("CONSTITUTION", "39")),
                 r"\b(?:women[’']?s? rights?|rights? (?:of|for) women)\b",
                 "**The Constitution protects equality and prohibits certain forms of sex discrimination.** Articles 14 and 15 cover those protections, and Article 16 covers equal opportunity in public employment. Article 39(d) directs the State towards equal pay for equal work. Under Article 37 this directive is not independently enforceable in court. Are you asking about work, inheritance, marriage or protection from violence?"),
    ResearchNote((("BNS", "100"), ("BNS", "101"), ("BNS", "106")),
                 r"(?=.*\b(?:driv\w*|car|vehicle)\b)(?=.*\b(?:suicide|murder|homicide)\b)(?=.*\b(?:hit|runs? over|ran over|driv\w*.*\bon\b|sleep\w*)\b)",
                 "**Being asleep on a road does not itself show suicide, and a collision does not itself establish murder.** If the person died, rash or negligent driving can fall under BNS Section 106(1); intention or knowledge may instead raise culpable homicide under Section 100 or murder under Section 101 if its requirements are met. If the person survived, different offences may apply. The outcome, what the driver knew or intended, and how the collision happened matter.",
                 allow_case_details=True),
    ResearchNote((("MVA", "185"),),
                 r"\b(?:drink[ -]?driving|drunk[ -]?driving|drunken driving|driv\w+ under the influence|"
                 r"drinking and driving|drunk drivers?|driv\w+ after drinking|(?:alcohol|blood alcohol).{0,35}driv\w+)\b",
                 "**Drink-driving is an offence under Section 185 of the Motor Vehicles Act, 1988.** "
                 "It applies to driving or attempting to drive a motor vehicle with more than **30 mg of alcohol per 100 mL of blood**, as detected by an authorised test. It also covers drug impairment that prevents proper control of the vehicle.\n\n"
                 "- **First offence:** up to six months in prison, a ₹10,000 fine, or both.\n"
                 "- **Subsequent offence:** up to two years in prison, a ₹15,000 fine, or both."),
    ResearchNote((("MVA", "4"),),
                 r"(?=.*\b(?:drive|driving)\b)(?=.*\b(?:age|underage|years? old|years?-old)\b)",
                 "**The usual minimum age to drive a car in a public place is 18.** A valid licence for the vehicle is also required. "
                 "Section 4 of the Motor Vehicles Act, 1988 allows a person aged 16 or over to drive a motorcycle of up to 50 cc, subject to licensing rules. The general minimum for a transport vehicle is 20, subject to Section 18."),
    ResearchNote((("CONSTITUTION", "21A"), ("RTE", "3")),
                 r"\b(?:right to (?:free |elementary )?education|education.{0,20}(?:a right|fundamental right)|"
                 r"right.{0,20}(?:free |compulsory )education|education law|article\s+21a)\b",
                 "**Article 21A makes free and compulsory education a fundamental right for children aged 6 to 14.** "
                 "Section 3 of the Right to Education Act, 2009 gives each child in that age range a right to free elementary education in a neighbourhood school."),
    ResearchNote((("ITA", "478"),),
                 r"\b(?:tax evas\w*|evad\w+ (?:income )?tax)\b",
                 "**The applicable law depends on the tax and the period.** For income tax under the Income-tax Act, 2025, "
                 "Section 478 covers wilful attempts to evade tax or its payment and also covers under-reporting. The law provides for fines and, in higher-amount cases, possible imprisonment. The 2025 Act took effect on 1 April 2026, and [the Section 536 transition rules](https://www.incometax.gov.in/iec/foportal/help/all-topics/e-filing-services/objective-and-scope-new-act) can preserve the 1961 Act for earlier periods.\n\n"
                 "Are you asking about income tax, GST, or another tax? Which financial year is involved?"),
    ResearchNote((("BNS", "318"), ("IPC", "420")), r"(?=.*318\s*\(4\))(?=.*420)(?=.*\b(?:punishment|penalt\w*|sentence|years?)\b)",
                 "**Both provisions carry up to seven years’ imprisonment and liability to a fine.** "
                 "That is the maximum term under Section 318(4) of the Bharatiya Nyaya Sanhita, 2023, and under historical Section 420 of the Indian Penal Code, 1860. "
                 "Which provision applies to a particular matter depends on the dates and applicable transition rules."),
    ResearchNote((("BNS", "318"),), r"(?=.*\bcheat\w*\b)(?=.*\b(?:failed delivery|(?:did not|didn.t|never) (?:arrive|deliver\w*)|non.delivery)\b)",
                 "**A failed delivery does not automatically amount to cheating.** Section 318, illustration (g), distinguishes a seller who dishonestly takes payment while intending from the start to withhold delivery "
                 "from a seller who originally intends to deliver and later breaks the contract. The facts provided do not establish what the seller intended when accepting payment.",
                 allow_case_details=True),
    ResearchNote((("BNS", "318"),), r"318\s*\(4\).*(?:years?|punish|sentence)|(?:punish|years?|sentence).*318\s*\(4\)",
                 "**BNS Section 318(4) carries up to seven years’ imprisonment and a fine.** "
                 "It applies when cheating dishonestly induces delivery of property or certain dealings with a valuable security or a document that can be converted into one."),
    ResearchNote((("BNS", "318"),), r"(?:count(?:s)? as|defin\w*|meaning|what is|explain).{0,40}cheating|318\(1\)",
                 "**Cheating under BNS Section 318(1) starts with deception.** It covers fraudulently or dishonestly inducing someone to deliver property or let someone retain it. "
                 "It also covers intentionally inducing an act or omission the person otherwise would have avoided, when that act or omission causes or is likely to cause harm. Dishonest concealment can amount to deception."),
    ResearchNote((("CONSTITUTION", "21"),), r"life.{0,22}personal libert|article\s+21\b.*(?:protect|right)",
                 "**Article 21 protects life and personal liberty.** A person can be deprived of either only according to procedure established by law."),
    ResearchNote((("BNSS", "58"), ("CONSTITUTION", "22")), r"(?:arrest|police|custody|detain).*(?:overnight|more than a day|24\s*hours|twenty.four hours|how long)"
                 r"|(?:how long|24\s*hours|more than a day).*(?:arrest|detain|police|magistrate)",
                 "**The general rule is 24 hours, excluding travel time to the magistrate.** Article 22(2) requires production before the nearest magistrate within that time and authorisation for detention beyond it. "
                 "BNSS Section 58 applies the police-custody limit to arrests without a warrant, subject to a magistrate’s order under Section 187. Article 22(3) sets exceptions to the constitutional rule."),
    ResearchNote((("IPC", "420"),), r"420.*(?:maximum|punishment|years|what was)",
                 "**Under historical IPC Section 420, the maximum was seven years’ imprisonment, with liability to a fine.** "
                 "The provision concerned cheating that dishonestly induced delivery of property or certain dealings with a valuable security. For a specific matter, the dates and applicable transition provisions matter."),
    ResearchNote((("ICA", "10"),), r"(?:agreement|agreements).*(?:enforceable|valid contract)|(?:enforceable|valid).*(?:contract|agreement)",
                 "**Section 10 requires free consent, parties competent to contract, lawful consideration, and a lawful object.** The agreement must also be one the Act does not expressly declare void. "
                 "Separate requirements for writing, witnesses or registration can still apply."),
    ResearchNote((("CPA", "35"),), r"who (?:can|may|is eligible to).*(?:consumer complaint|section\s+35)",
                 "**A consumer can file a complaint with the District Commission under Section 35.** A recognised consumer association may also file, even if the consumer is not a member. "
                 "Consumers with the same interest may file on behalf of the group with the Commission’s permission. The Central Government, Central Authority, or State Government may also file."),
    ResearchNote((("CPA", "69"),), r"(?:time limit|limitation|deadline).*(?:consumer|complaint).*(?:act|commission)|(?:consumer protection act|consumer commission).*(?:time limit|limitation|deadline)",
                 "**Section 69 generally gives two years from the date the cause of action arose.** A Consumer Commission can admit a late complaint if sufficient cause for the delay is shown and it records its reasons."),
    ResearchNote((("BSA", "63"),), r"(?:admissib\w*|certificate).*(?:electronic records?|digital evidence)|(?:electronic records?|digital evidence).*(?:admissib\w*|certificate)",
                 "**Section 63 of the Bharatiya Sakshya Adhiniyam governs admission of electronic records as computer outputs.** It sets conditions on how the record was produced and calls for a certificate identifying the record and how it was produced when it is submitted for admission."),
    ResearchNote((("BNSS", "531"),), r"pending.*(?:crpc|code of criminal procedure|bnss)|(?:appeal|trial|investigation).*(?:already pending|when the bnss|before the bnss)",
                 "**Proceedings already pending immediately before the BNSS came into force continue under the old CrPC.** Section 531(2)(a) saves pending appeals, applications, trials, inquiries and investigations. They continue under the Code of Criminal Procedure, 1973 as it stood immediately before commencement."),
    ResearchNote((("BSA", "170"),), r"170.*(?:pending|repeal|saving)|pending.*(?:sakshya|indian evidence act)",
                 "**Section 170 saves proceedings that were already pending immediately before the BSA commenced.** The Indian Evidence Act, 1872 continues to apply to those pending proceedings under the savings clause."),
)

CASE_DETAILS = re.compile(r"\b(?:my|our|i was|i am|i have|employer|landlord)\b", re.I)
UNINDEXED_TOPICS = (
    (r"\b(?:right to information act|rti act)\b", "Right to Information Act, 2005"),
    (r"\b(?:gst act|cgst act|gst.{0,20}evas\w*|evas\w*.{0,25}gst)\b", "Central Goods and Services Tax Act, 2017"),
    (r"\bincome[ -]tax act(?:,\s*|\s+)1961\b", "Income-tax Act, 1961"),
)
OUTSIDE_RESEARCH = re.compile(
    r"\b(?:photosphere|recipe|weather forecast|astronomical|football score|palindrome.{0,30}python"
    r"|who (?:is|was) (?:the )?prime minister)\b", re.I,
)
OFFICIAL_HOSTS = {"indiacode.nic.in", "upload.indiacode.nic.in", "indiacode.gov.in", "legislative.gov.in",
                  "incometaxindia.gov.in", "labour.gov.in", "moef.gov.in", "wipo.int"}


def unindexed_topic(query: str) -> str | None:
    return next((name for pattern, name in UNINDEXED_TOPICS if re.search(pattern, query, re.I)), None)


def official_source(chunk: Chunk) -> bool:
    try:
        host = urlsplit(chunk.source_url or "").hostname or ""
    except ValueError:
        return False
    return host.removeprefix("www.") in OFFICIAL_HOSTS and "sample_placeholder" not in (chunk.source or "").lower()


def reviewed_answer(query: str, chunks: list[Chunk], statuses: frozenset[DocumentStatus] | None):
    if len(query.split()) > 45:
        return None
    keys = provision_keys(query)
    has_case_details = bool(CASE_DETAILS.search(query))
    for note in NOTES:
        if has_case_details and not note.allow_case_details:
            continue
        if keys and not keys.issubset(note.provisions):
            continue
        if not re.search(note.intent, query, re.I):
            continue
        sources = []
        for key in note.provisions:
            match = min((chunk for chunk in chunks if chunk.source_type == SourceType.LEGAL
                          and (document_key(chunk), chunk.section or "") == key
                          and (statuses is None or chunk.status in statuses)
                          and official_source(chunk)),
                        key=lambda chunk: chunk.status != DocumentStatus.IN_FORCE, default=None)
            if match is None:
                break
            sources.append(match)
        if len(sources) == len(note.provisions):
            return note.answer, sources
    return None
