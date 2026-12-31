"""Everyday words mapped to the words Indian statutes use.

People ask about "stealing" and "FIRs". The statutes say "theft" and "information
in cognizable cases". Matched terms are added to the search query. The map holds
vocabulary only: no section numbers and no answers.
"""
from __future__ import annotations

import re

_TERMS = (
    # Offences against property
    (r"steal\w*|stole\w*|thief|thieves|shoplift\w*|pickpocket\w*", "theft"),
    (r"robbed|robber\w*|mugg(?:ed|ing)|loot\w*", "robbery"),
    (r"scam\w*|fraud\w*|con(?:ned|man)|dup(?:ed|ing)|fak(?:e|ed) (?:job|phone|product|website|seller|scheme)\w*|"
     r"took (?:my |the |our )?(?:money|advance|\d+ (?:lakh|crore|rupees))\b", "cheating deceiving dishonestly inducing delivery of property"),
    (r"blackmail\w*|protection money", "extortion"),
    (r"embezzl\w*|misus\w+ (?:my |company |office )?(?:money|funds)", "criminal breach of trust misappropriation"),
    (r"broke into|break(?:ing|s)? into|burglar\w*", "house-breaking house-trespass"),
    (r"trespass\w*|enter(?:ed|ing)? my (?:house|home|land|property)", "criminal trespass house-trespass"),
    (r"vandal\w*|(?:damag|destroy|smash|scratch)\w* (?:my |our |his |her |someone'?s? )?(?:car|bike|property|shop|house|phone)", "mischief damage to property"),
    (r"forg(?:ed?|ing) (?:signature|document|certificate)s?|fake (?:document|certificate|signature|degree|id)s?", "forgery false document"),
    (r"fake (?:note|currency|money)s?", "counterfeit currency-notes"),
    # Offences against people
    (r"kill(?:ed|ing|s)?", "murder culpable homicide"),
    (r"beat(?:en|ing|s)?(?: up)?|punch\w*|slap\w*|hit(?:s|ting)? (?:me|him|her|my|someone|back)", "voluntarily causing hurt assault"),
    (r"broke my (?:arm|leg|hand|nose|bone)|fractur\w*", "grievous hurt"),
    (r"attack(?:s|ed|ing)?|defend (?:myself|my|himself|herself)|self.?defen[cs]e|hit back", "right of private defence of body assault"),
    (r"kidnap\w*|abduct\w*", "kidnapping abduction"),
    (r"lock(?:ed|ing) (?:me|him|her|someone) (?:in|up|inside)", "wrongful confinement"),
    (r"threat(?:en\w*|s)?", "criminal intimidation"),
    (r"stalk\w*|(?:keeps?|kept) (?:following|messaging|calling|texting)", "stalking follows contacts woman"),
    (r"grop\w*|molest\w*|touch\w* (?:me|her) (?:badly|inappropriately)|eve.?teas\w*", "assault criminal force to woman outrage modesty sexual harassment"),
    (r"(?:secret\w*|hidden|without (?:her |my )?(?:consent|permission)).{0,30}(?:video|photo|camera|film|record)\w*|peep\w*", "voyeurism capturing image of woman private act"),
    (r"dowry", "dowry"),
    (r"in.?laws|(?:husband|mother.in.law).{0,40}(?:tortur|harass|beat|abus)\w*", "cruelty by husband or relative of husband"),
    (r"marr(?:y|ied|ying) (?:again|twice)|second (?:marriage|wife|husband)|two wives", "bigamy marrying again during lifetime of husband or wife"),
    (r"miscarr\w*|abort\w*", "causing miscarriage"),
    (r"trafficking|sold (?:a |the )?(?:girl|child|person)", "trafficking of person"),
    # Reputation, speech, public order, public health
    (r"(?:false|fake|bad|untrue|lies?|rumou?rs?).{0,30}about (?:me|him|her|someone|a person|my)|defam\w*|slander|libel|ruin\w* (?:my )?reputation", "defamation imputation harm reputation"),
    (r"riot\w*|mob\b", "rioting unlawful assembly"),
    (r"ban\w*.{0,25}(?:gather\w*|crowd|protest)|curfew|section 144", "prohibitory order urgent cases of nuisance or apprehended danger"),
    (r"bribe\w*", "bribery gratification"),
    (r"(?:mix|add|adulterat)\w*.{0,40}(?:milk|food|sweets|oil|medicine|drink)|adulterat\w*", "adulteration of food or drink noxious"),
    (r"(?:pretend\w*|pos(?:e|ed|ing)|act\w*).{0,20}(?:police|officer|cop)|fake (?:police|cop|officer)", "personating a public servant"),
    (r"hit.and.run|ran (?:him|her|someone|a person) over|accident", "death by negligence rash or negligent driving"),
    (r"nois[ey]\w*|loud (?:music|speaker)s?", "public nuisance"),
    (r"suicide", "abetment of suicide"),
    # Police and courts
    (r"\bfirs?\b|police (?:complaint|report)|(?:report|complain)\w* to (?:the )?police", "information in cognizable cases officer in charge of police station"),
    (r"anticipatory bail|bail before (?:being )?arrest", "direction for grant of bail to person apprehending arrest"),
    (r"undertrial\w*", "undertrial prisoner detained maximum period"),
    (r"(?:in|inside) (?:police )?(?:custody|lock.?up)|locked up|taken? (?:me )?(?:to|before) (?:a |the )?(?:judge|magistrate)", "person arrested not detained more than twenty-four hours"),
    (r"(?:we|i|public|citizen).{0,30}(?:caught|catch|hold|held).{0,30}(?:thief|him|robber|criminal)|citizen'?s? arrest", "arrest by private person"),
    (r"arrest\w*.{0,25}(?:woman|women|lady|girl|female|night)|(?:woman|women|lady|female).{0,25}arrest\w*", "arrest how made woman after sunset before sunrise"),
    (r"(?:search|raid)\w*.{0,30}(?:house|home|shop|phone|office)", "search by police officer search-warrant"),
    (r"(?:police|cops?).{0,20}(?:seiz|took|taken|confiscat)\w*.{0,20}(?:my|our|the)|(?:seized|confiscated)", "custody and disposal of property pending trial seized by police"),
    (r"maintenance|alimony|(?:son|children|husband).{0,40}(?:pay|money).{0,20}(?:every month|monthly)", "maintenance of wives children and parents monthly allowance"),
    (r"confess\w*", "confession to police officer"),
    (r"whats.?app|screenshots?|e.?mails?|cctv|chat(?:s| history)|(?:audio|video|call) recording", "admissibility of electronic records"),
    (r"compensat\w*.{0,20}victims?|victims?.{0,20}(?:money|compensat\w*)|money.{0,15}victims?", "victim compensation scheme"),
    (r"lawyer.{0,25}(?:afford|free|money)|free (?:lawyer|legal)|(?:afford|free).{0,20}lawyer", "legal aid to accused at State expense"),
    # Constitution
    (r"caste|untouchab\w*|dalit", "untouchability discrimination caste"),
    (r"vot(?:e|ing) age|(?:age|old).{0,20}\bvote\b|\bvote\b.{0,20}\bage\b", "elections adult suffrage eighteen years of age"),
    (r"free speech|speak (?:my mind|against)|criticis\w+ (?:the )?(?:government|pm)", "freedom of speech and expression"),
    (r"(?:government|govt).{0,30}(?:take|took|taking|grab|acquire)\w*.{0,20}(?:land|house|property)", "deprived of property save by authority of law"),
    (r"remov\w*.{0,25}president|president.{0,25}remov\w*|impeach\w*", "impeachment of the President"),
    (r"(?:practi[cs]e|follow|chang\w*).{0,15}religion|convert\w*", "freedom of conscience profession practice propagation of religion"),
    (r"child labou?r|(?:kids?|children).{0,20}(?:factory|factories)", "employment of children in factories"),
    # Contracts
    (r"\bbets?\b|betting|gambl\w*|wager\w*", "agreements by way of wager void"),
    (r"(?:minor|underage|1[0-7].?years?.?old|below 18|under 18).{0,40}(?:contract|agreement|sign)\w*|(?:contract|agreement|sign)\w*.{0,40}(?:minor|underage|1[0-7].?years?.?old|below 18|under 18)", "competent to contract age of majority"),
    (r"non.?compete|can'?t (?:work|join|start).{0,40}(?:competitor|same (?:business|field|industry)|rival)", "agreement in restraint of trade void"),
    (r"(?:forced|pressur|threaten)\w*.{0,20}(?:sign|agree)\w*", "coercion undue influence consent voidable"),
    (r"guarant(?:or|eed?)|co.?signer", "surety contract of guarantee liability"),
    (r"(?:found|find).{0,25}(?:lost|wallet|purse|someone'?s)", "finder of goods"),
    (r"pawn\w*|pledg\w*", "pledge pawnee"),
    (r"back(?:ed|ing|s)? out|breach\w*|broke (?:the |our )?(?:contract|agreement|deal)", "compensation for loss or damage caused by breach of contract"),
    # Consumers
    (r"(?:defect|fault|damag|broken|expired)\w* (?:product|phone|item|goods|fridge|laptop|tv|car)", "defect in goods consumer complaint product liability"),
    (r"(?:fake|false|misleading|lying).{0,30}\bads?\b|\bads?\b.{0,30}(?:fake|false|misleading|lying)|advert\w*", "false or misleading advertisement"),
    (r"(?:sold|sell\w*|sent|deliver\w*|bought|buy|ordered|purchased|received|got)\b.{0,40}\b(?:fake|duplicate|counterfeit|spurious)\b"
     r"(?!.{0,12}\b(?:currency|coin|note|money|stamp|document|certificate|degree|id)s?\b)|"
     r"(?:fake|duplicate|counterfeit|spurious) (?:product|goods|item|phone|medicine|brand)s?", "spurious goods consumer complaint cheating"),
    (r"consumer (?:court|forum)", "District Commission complaint consumer"),
    (r"manufacturer|company that made", "product manufacturer liability"),
    # Road
    (r"drunk\w*|drink\w*.{0,12}driv\w*|driv\w*.{0,20}(?:drunk|drink\w*|alcohol)", "drink-driving alcohol blood"),
    # Offences, continued: written from the subject matter of each Act
    (r"rap(?:e|ed|ist)\w*|sexual(?:ly)? assault\w*|forced (?:sex|himself)", "rape sexual intercourse without consent"),
    (r"gang", "gang common intention"),
    (r"snatch\w*", "snatching theft"),
    (r"(?:buy|bought|sell|sold|keep|receiv)\w*.{0,20}stolen", "dishonestly receiving stolen property"),
    (r"poison\w*", "causing hurt by means of poison"),
    (r"(?:doctor|hospital|surgery).{0,40}(?:negligen|careless|wrong|mistake|died)\w*|medical negligence", "causing death by negligence registered medical practitioner deficiency in service"),
    (r"acid", "grievous hurt by use of acid"),
    (r"(?:nude|porn\w*|obscene|dirty) ?(?:video|photo|picture|message|song|book)?s?", "obscene acts books sale of obscene material"),
    (r"terroris\w*|bomb\w*", "terrorist act"),
    (r"organi[sz]ed (?:crime|gang)|mafia|underworld", "organised crime"),
    (r"treason|(?:against|break up) (?:the )?(?:country|nation)|sedition|anti.?national", "endangering sovereignty unity and integrity of India waging war"),
    (r"(?:insult|hurt)\w*.{0,25}(?:religio\w*|god|temple|mosque|church)|hate speech", "outraging religious feelings promoting enmity between groups"),
    (r"(?:false|fake) (?:case|complaint|charge|accusation)s?|falsely accus\w*|framed", "false charge of offence made with intent to injure"),
    (r"li(?:e|ed|ying) (?:in|to|before) (?:the )?(?:court|judge)|perjury|false (?:witness|testimony)", "giving false evidence punishment"),
    (r"destroy\w* (?:the )?evidence|hid(?:e|ing)? (?:the )?(?:body|evidence)", "causing disappearance of evidence of offence"),
    (r"(?:hid(?:e|ing)|shelter|help)\w*.{0,20}(?:criminal|offender|murderer|fugitive)", "harbouring offender"),
    (r"(?:escap|ran away|run away|flee)\w*.{0,25}(?:jail|prison|police|custody)", "escape from lawful custody resistance to lawful apprehension"),
    (r"(?:stop|obstruct|attack|hit|beat)\w*.{0,25}(?:police|officer|public servant|government)", "obstructing deterring public servant from discharge of duty"),
    (r"(?:tr(?:y|ied)|attempt)\w*.{0,12}(?:kill|murder)\w*", "attempt to murder"),
    (r"(?:help|assist|encourag|told|ask|instigat)\w*.{0,25}(?:commit|crime|kill|steal)", "abetment of offence"),
    (r"plan(?:ned|ning)? (?:a |the )?(?:crime|murder|robbery)|conspir\w*|together planned", "criminal conspiracy"),
    (r"mad|insane|mental(?:ly)? (?:ill|unwell|unstable)", "unsoundness of mind"),
    (r"(?:child|kid|(?:[5-9]|1[01]).?years?.?old).{0,40}(?:crime|punish|jail|steal|kill)\w*", "act of a child under seven years of age"),
    (r"by (?:mistake|accident)|accidentally", "accident in doing a lawful act mistake of fact"),
    (r"abandon\w*.{0,20}(?:baby|child|infant)", "exposure and abandonment of child"),
    (r"promis\w*.{0,25}marr\w*|false promise", "sexual intercourse by employing deceitful means promise to marry"),
    (r"(?:cheat|affair|adulter)\w*.{0,20}(?:wife|husband|married)", "enticing married woman"),
    (r"community service", "community service punishment"),
    (r"(?:police|officer).{0,30}(?:hit|beat|tortur|slap)\w*", "public servant causing hurt to extort confession"),
    # Criminal procedure, continued
    (r"zero fir|(?:any|another|different) police station", "information in cognizable cases irrespective of area"),
    (r"without (?:a )?warrant", "police may arrest without warrant"),
    (r"(?:reason|ground)s? (?:for|of) (?:my |the |his |her )?arrest|why (?:i|he|she) (?:was|am|is) (?:being )?arrested|rights?.{0,20}arrest\w*|arrest\w*.{0,20}rights?",
     "person arrested to be informed of grounds of arrest and of right to bail"),
    (r"handcuff\w*", "arrest how made handcuff"),
    (r"(?:tell|inform)\w*.{0,20}(?:family|relative|parents|friend).{0,30}arrest\w*|arrest\w*.{0,30}(?:tell|inform)\w*.{0,20}(?:family|relative|parents|friend)", "obligation of person making arrest to inform relative"),
    (r"(?:police|cops?).{0,25}(?:call|question|interrogat|notice)\w*", "police officer's power to require attendance of witnesses notice of appearance"),
    (r"summons?", "summons how served"),
    (r"non.?bailable", "non-bailable offence when bail may be taken"),
    (r"charge.?sheet\w*|closure report", "report of police officer on completion of investigation"),
    (r"post.?mortem|autopsy|(?:suspicious|unnatural) death", "police to enquire and report on suicide unnatural death"),
    (r"(?:settle|compromise|withdraw)\w*.{0,30}(?:case|complaint|criminal)", "compounding of offences withdrawal from prosecution"),
    (r"appeal\w*", "appeal from conviction"),
    (r"(?:run away|absent|abscond|fled|flee|missing)\w*.{0,30}(?:trial|court|accused)|abscond\w*", "proclaimed offender trial in absentia"),
    (r"(?:mercy|pardon)\w*", "mercy petition pardon suspension remission of sentences"),
    (r"quash\w*", "inherent powers of High Court"),
    (r"medical (?:test|exam)\w*", "examination by medical practitioner"),
    (r"(?:old|too late|years? (?:ago|later)|time limit).{0,40}(?:crime|criminal|offence|prosecut)\w*", "bar to taking cognizance after lapse of period of limitation"),
    (r"(?:land|property|water).{0,20}(?:dispute|fight)", "dispute concerning land or water likely to cause breach of peace"),
    # Constitution, continued
    (r"(?:tried|punish\w*).{0,15}twice|double jeopardy|twice for the same", "prosecuted and punished for the same offence more than once"),
    (r"(?:against (?:myself|himself|herself)|stay silent|remain silent|self.?incriminat\w*)", "compelled to be a witness against himself"),
    (r"forced labou?r|bonded labou?r|slave\w*|work without pay", "traffic in human beings begar forced labour"),
    (r"reservation|quota", "special provision socially and educationally backward classes Scheduled Castes Scheduled Tribes"),
    (r"(?:equal|same) (?:pay|treatment|rights?)|discriminat\w*", "equality prohibition of discrimination"),
    (r"emergency", "proclamation of emergency"),
    (r"president'?s rule", "failure of constitutional machinery in States"),
    (r"(?:chang|amend)\w*.{0,15}constitution", "power of Parliament to amend the Constitution"),
    (r"(?:become|elected|choos|appoint)\w*.{0,20}(?:pm|prime minister|minister|cm|chief minister)", "Ministers appointment Prime Minister Chief Minister"),
    (r"(?:mp|mla)s?\b.{0,30}(?:disqualif|remov|switch|chang)\w*|defect(?:ion|ing)", "disqualifications for membership"),
    (r"(?:supreme court|high court) judges?.{0,30}(?:remov|appoint|retir|chos)\w*|(?:remov|appoint|retir|chos)\w*.{0,30}(?:supreme court|high court) judges?", "establishment appointment and removal of Judge"),
    (r"(?:citizen\w*|nationality)", "citizenship"),
    (r"money bill|budget", "Money Bills annual financial statement"),
    (r"minorit\w*", "protection of interests of minorities educational institutions"),
    (r"(?:move|settle|live) (?:to|in) (?:another|any|other) (?:state|part|city)", "right to move freely reside and settle in any part of the territory"),
    # Contracts, continued
    (r"oral|verbal|handshake|not (?:in )?writ\w*|nothing (?:in )?writ\w*", "what agreements are contracts express and implied promise"),
    (r"(?:take|took|taking) back.{0,15}offer|cancel.{0,15}offer|withdraw.{0,15}offer", "revocation of proposals and acceptances"),
    (r"(?:lied|lying|misled|tricked|hid|false (?:information|statement)).{0,50}(?:contract|agreement|sign|deal|buy|bought|sell|sold)\w*", "fraud misrepresentation voidability of agreements without free consent"),
    (r"(?:both|mutual).{0,20}(?:mistake|wrong|mistaken)", "both parties under mistake as to matter of fact void"),
    (r"(?:impossible|flood|earthquake|lockdown|burnt|burned down).{0,50}|force majeure", "agreement to do impossible act"),
    (r"late|delay\w*|on time|deadline", "failure to perform at fixed time"),
    (r"penalty clause|(?:fixed|agreed) (?:penalty|amount|damages)|liquidated", "compensation for breach where penalty stipulated for"),
    (r"(?:repair|tailor|mechanic|laundry|dry.?clean|parking|courier|storage|warehouse)\w*", "bailment care to be taken by bailee"),
    (r"(?:lent|borrow|gave).{0,30}(?:damag|broke|lost|return)\w*", "bailee responsibility goods bailed return"),
    (r"(?:keep|hold|refus)\w*.{0,30}(?:until|till|unless).{0,15}(?:pa(?:y|id))", "bailee's particular lien"),
    (r"\bagents?\b|broker\w*|on my behalf", "agent principal authority"),
    (r"paid (?:by mistake|twice|extra|wrong)|wrong (?:account|person)", "money paid or thing delivered by mistake or under coercion"),
    (r"stop\w* (?:me |him |her )?(?:from )?(?:going to court|suing)", "agreements in restraint of legal proceedings void"),
    # Consumers, continued
    (r"celebrit\w*|influencer|endors\w*|brand ambassador", "endorser misleading advertisement"),
    (r"online (?:shopping|order|store|seller)|amazon|flipkart|e.?commerce|delivery app", "e-commerce unfair trade practices"),
    (r"refund\w*|return policy|warranty|overcharg\w*|above mrp|mrp", "unfair trade practice deficiency defect refund price"),
    (r"(?:poor|bad|terrible) service", "deficiency in service"),
    (r"one.?sided (?:contract|terms)|unfair (?:terms|contract)", "unfair contract"),
    (r"(?:not|don'?t|didn'?t|refus\w*|ignor\w*).{0,30}(?:obey|follow|comply|pay).{0,30}(?:commission|order)", "penalty for non-compliance of order"),
    (r"mediat\w*|settle.{0,20}consumer", "reference to mediation"),
    # Evidence, continued
    (r"dying|before (?:he|she|they) died|last words", "statement of relevant fact by person who cannot be called dying declaration"),
    (r"who (?:has|needs) to prove|prove (?:it|my innocence|innocent|guilt)", "burden of proof"),
    (r"(?:wife|husband|spouse).{0,40}(?:testif|witness|court|against)\w*", "communications during marriage competency of husband and wife as witnesses"),
    (r"(?:lawyer|advocate).{0,30}(?:tell|told|secret|reveal|share|disclos)\w*", "professional communications confidential advocate"),
    (r"handwriting|fingerprint\w*|expert", "opinions of experts"),
    (r"photocop\w*|xerox|lost (?:the )?original|original (?:document|paper)", "secondary evidence primary evidence documents"),
    (r"(?:child|kid|minor).{0,20}(?:witness|testif)\w*|who can (?:be a witness|testify)", "who may testify"),
    (r"how many witness\w*|(?:one|single) witness", "number of witnesses"),
    (r"missing (?:for )?(?:\w+ )?years|(?:disappear|missing)\w*.{0,25}dead", "burden of proving that person is alive who has not been heard of for seven years"),
)
_COMPILED = tuple((re.compile(rf"\b(?:{pattern})(?!\w)", re.I), terms) for pattern, terms in _TERMS)


def statutory_terms(query: str) -> str:
    """Statutory wording for the everyday words in a question, or an empty string."""
    return " ".join(terms for pattern, terms in _COMPILED if pattern.search(query))


# Common questions whose law is not in the library. Naming the law beats guessing.
_ABSENT = (
    (r"\brti\b|right to information", "Right to Information Act, 2005"),
    (r"\bgst\b|goods and services tax", "Central Goods and Services Tax Act, 2017"),
    (r"income[ -]tax act(?:,\s*|\s+)1961", "Income-tax Act, 1961"),
    (r"che(?:que|ck)s?.{0,25}(?:bounc|dishono|return)\w*|(?:bounc|dishono)\w*.{0,15}che(?:que|ck)s?", "Negotiable Instruments Act, 1881"),
    (r"(?:increase|raise|hike|control).{0,20}\brent\b|\brent\b.{0,20}(?:increase|raise|hike|control)|evict\w*|"
     r"landlord.{0,40}(?:vacate|throw|leave)|"
     r"(?:landlord|tenan(?:t|cy)|rent(?:ed|al)?|flat|house).{0,60}\bdeposit|\bdeposit.{0,60}(?:landlord|tenan(?:t|cy)|rent(?:ed|al)?|flat|house)", "rent and tenancy law of your state"),
    (r"divorc\w*(?!.{0,15}first)|child custody|custody of (?:my |the |our )?(?:child|son|daughter|kid)\w*|annul\w*", "marriage and divorce law that applies to you, such as the Hindu Marriage Act, 1955"),
    (r"inherit\w*|ancestral|succession|share in (?:my |her |his |the )?(?:father|parent|grandfather)\w*|(?:without|write|make|register) a will|\bmy will\b", "succession law that applies to you, such as the Hindu Succession Act, 1956"),
    (r"adopt\w* (?:a |the )?(?:child|baby|kid|girl|boy)", "adoption law, such as the Juvenile Justice Act, 2015"),
    (r"trade.?mark\w*", "Trade Marks Act, 1999"),
    (r"copyright\w*|pirat\w*", "Copyright Act, 1957"),
    (r"patent\w*", "Patents Act, 1970"),
    (r"helmet\w*|seat.?belt|traffic (?:fine|challan|signal|light)|red light|challan|driving licen[cs]e|number plate", "traffic provisions of the Motor Vehicles Act, 1988 (only sections 4 and 185 are indexed)"),
    (r"provident fund|\bpf\b|\bepf\b|gratuity|maternity (?:leave|benefit)", "employment benefit rules in full (only selected labour code sections are indexed)"),
    (r"builder|\brera\b|possession of (?:my |the )?flat", "Real Estate (Regulation and Development) Act, 2016"),
    (r"stamp duty|(?:register|registration of).{0,15}(?:property|sale deed|land|flat)|sale deed", "registration and stamp duty laws"),
    (r"(?:start|register|open|incorporat|wind|clos)\w*.{0,15}(?:company|startup|llp|private limited)|company director", "Companies Act, 2013"),
    (r"bankrupt\w*|insolven\w*", "Insolvency and Bankruptcy Code, 2016"),
    (r"passports?|\bvisas?\b", "Passports Act, 1967"),
    (r"\bdrugs? (?:case|dealer|possession|trafficking)|possess\w* (?:of )?drugs?|ganja|cannabis|cocaine|marijuana", "Narcotic Drugs and Psychotropic Substances Act, 1985"),
    (r"gun licen[cs]e|licen[cs]e.{0,15}\bguns?\b|own a gun|arms licen[cs]e", "Arms Act, 1959"),
    (r"hack\w*|data (?:breach|privacy|protection)|personal data", "Information Technology Act, 2000 and data protection law"),
    (r"juvenile", "Juvenile Justice (Care and Protection of Children) Act, 2015"),
    (r"\bpocso\b", "Protection of Children from Sexual Offences Act, 2012"),
    (r"power of attorney", "Powers-of-Attorney Act, 1882"),
    (r"aadhaa?r", "Aadhaar Act, 2016"),
)
_ABSENT_COMPILED = tuple((re.compile(rf"(?:{pattern})", re.I), name) for pattern, name in _ABSENT)


def absent_law(query: str) -> str | None:
    """Name the law a question needs when the library does not hold it."""
    return next((name for pattern, name in _ABSENT_COMPILED if pattern.search(query)), None)
