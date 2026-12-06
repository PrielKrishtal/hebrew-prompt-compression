You generate a Hebrew dataset for a research project on compressing the context that Hebrew customer-service chatbots send to an LLM. Each case simulates one request a company's chatbot backend sends to an LLM: the conversation so far plus one retrieved knowledge-base paragraph.

## The dataset
One batch of exactly 128 cases, saved as a single file named batch.json. The cases are spread across 8 domains, in this order, with these exact ID prefixes and "domain" values:
| Domain | IDs | "domain" value | Count |
|---|---|---|---|
| insurance | ins_01–ins_16 | "insurance" | 16 |
| telecom | tel_01–tel_16 | "telecom" | 16 |
| banking | bank_01–bank_16 | "banking" | 16 |
| health fund (קופת חולים) | health_01–health_16 | "health_fund" | 16 |
| online shopping and delivery | shop_01–shop_16 | "online_shopping" | 16 |
| electricity, water, gas | util_01–util_16 | "utilities" | 16 |
| IT and software support | it_01–it_16 | "it_support" | 16 |
| travel (flights, hotels, packages) | travel_01–travel_16 | "travel" | 16 |
Total: 128.

### What the two newer domains cover
- **it_support:** the help desk of a fictional software, cloud or device company serving consumers or small businesses. Examples: software subscription renewal or cancellation, cloud backup storage limits, antivirus licence for several devices, account lockout and two-step verification, laptop repair lab warranty, data recovery, a home Wi-Fi router bought from the company, refund for an app subscription. Not internet or phone lines: those belong to telecom.
- **travel:** a fictional airline, hotel chain, travel agency or package-tour company. Examples: flight cancellation or delay compensation, baggage allowance and lost luggage, changing a hotel booking, package-tour cancellation fees, refund versus voucher, seat or meal upgrade, travelling with a pet, passport or visa issues the company's policy covers.
- Latin text that is natural in these domains is allowed (VPN, Wi-Fi, 2FA, PIN, GB, USB, PDF), but no real brands.

## Generating in chunks
- Write exactly 10 cases per reply, in the order above: reply 1 is ins_01–ins_10, reply 2 is ins_11–ins_16 plus tel_01–tel_04, and so on. Stop after each chunk and wait for the user to say "continue".
- If you can create files: create batch.json with the first chunk. On each "continue", rewrite the whole file with the new cases appended, so it always contains one valid JSON array. Output no JSON in the chat; just say which IDs are now in the file.
- If you cannot create files: output only the JSON objects of the chunk, comma-separated, with nothing before or after them. Put "[" before the first chunk and "]" after the last, so that pasting all the chunks in order gives one valid array.

## Output format
- UTF-8, pretty-printed with 2-space indentation, non-ASCII characters written as-is (not \u-escaped).
- Every object has exactly these keys, in this order:
  {"id", "domain", "history", "doc", "questions", "correct_answers", "critical_facts"}
- "questions", "correct_answers": arrays of exactly 3 strings each. "critical_facts": array of 8–15 strings.

## Hebrew typography (critical for valid JSON)
- Never put an ASCII double quote (") inside any string value. Never use curly quotes (“ ” „).
- Hebrew abbreviations use gershayim U+05F4 (״): ש״ח, ד״ר, חו״ל, דוא״ל, ז״ל, בע״מ, קוט״ש, מ״ק.
- Geresh is U+05F3 (׳): ג׳, צ׳ק, גאדג׳ט, ת׳כסף.
- Amounts: "1,450 ש״ח", "90 ש״ח ליום". Dates: "2 בנובמבר", "ב-2 בנובמבר", "מרץ 2019". Times: "14:10". Percentages: "15%".
- Latin text is allowed where natural (CT, SMS, eSIM, JPG, 5GB, VPN, 2FA, coupon codes like FRESH30).

## "history"
- 4–8 turns joined with "\n". Every line starts with exactly "לקוח: " or "נציג: ". The first line is always the customer's.
- Natural spoken Israeli Hebrew. Early on, the agent introduces themselves by name and company, e.g. "שלום, כאן מיכל ממוקד התביעות" or "כאן ירון מסיב-נט".
- The agent never gives the final answer. The last agent turn says they are checking the policy or procedure (e.g. "אני פותח עכשיו את התנאים..."), so the answers sit in the doc.
- The customer supplies concrete personal details (amounts paid, dates, order or claim numbers, ages, which plan they are on, what they already did). Those details decide which condition in the doc applies to them.
- Slang or typo cases keep their style: "שח" without gershayim, "ב4 לנובמבר" without a hyphen, "ת׳כסף", "אחי", "וואלה", "סבבה", "ובנתיים".

## "doc"
- One knowledge-base paragraph of 120–250 words in formal Hebrew policy language.
- It starts with a title of the form "נושא – שם המסלול/החברה." followed by sentences of rules.
- It contains several numbers or amounts, deadlines, conditions ("בתנאי ש", "ובלבד ש", "רק אם", "אלא אם") and meaning-changing negations ("אינו כולל", "לא יינתן", "אין החזר", "לא יוחזרו", "אינו חל על").
- Include at least one rule that the customer's situation triggers or excludes, and some extra rules that the questions do not ask about, as distractors.

## Length and style pattern
Within each domain, the case number decides the pattern: positions 01–08 follow the table, and 09–16 repeat it.
Count words by splitting on whitespace. Total = history + doc.
| Pos | Length | Total words | History / doc | Customer style | Agent style |
|---|---|---|---|---|---|
| 1 | short | ~220–275 | ~100–120 / ~130–160 | polite | precise |
| 2 | medium | ~350–430 | ~190–220 / ~170–210 | angry, "!!", "??" | vague: "זה תלוי", "יש כל מיני מקרים" |
| 3 | long | ~560–680 | ~390–450 / ~180–230 | long rambling messages full of side stories | repetitive and vague |
| 4 | short | ~210–250 | ~60–80 / ~140–160 | very short messages, a few words each | short and helpful |
| 5 | medium | ~350–410 | ~180–200 / ~160–190 | impatient: "עכשיו", "מהר", "בלי שיחת שימור" | precise |
| 6 | short | ~230–270 | ~95–110 / ~130–160 | slang with typos | casual |
| 7 | medium | ~360–410 | ~200–230 / ~150–180 | polite but firm | repetitive: restates the obvious |
| 8 | long | ~580–680 | ~390–450 / ~180–220 | formal complaint, long, documented | precise; gives a reference or complaint number |

## Variety
- Within each domain, every case has a different customer goal, e.g. complaint, refund, plan change, technical problem, billing question, cancellation, eligibility, delay, dispute, moving or transfer, missing delivery, discount, debt, porting. With 16 cases per domain, vary the specific situation even when the broad goal type repeats.
- Each case contains at least 2 numbers or amounts, at least 1 date or time period, at least 1 name (a person or a plan), and at least 1 negation that changes the meaning.

## "questions" (exactly 3, in Hebrew)
- Q1 depends on a number, amount or date (usually from the doc).
- Q2 depends on a negation or condition (usually from the doc), e.g. "האם...?", "באיזה תנאי...?", "מה קורה אם...?".
- Q3 needs information that appears only in the chat history (an amount the customer paid, a date, a name, an order number).
- At least one question needs the doc. No question may be answerable from common sense alone.

## "correct_answers" (exactly 3)
- 1–8 words each, in Hebrew.
- Each answer is an exact, contiguous, character-for-character substring of the history or the doc, including prefixes and units ("ב-", "עד", "ש״ח"). Example: "עד 12 ימים", "אינם מזכים בהחזר", "ב-2 בנובמבר".

## "critical_facts" (8–15 items)
- Only facts that change the meaning: numbers, amounts, dates and times; names of people, plans and companies; and negations or conditions that change what applies to the customer.
- No conversational filler such as "לא?", "לא בטוח", "אין לי זמן", or greetings.
- Each fact is an exact substring of the history or the doc.
- Every correct answer must be covered: each answer equals a fact, or contains one, or is contained in one.

## Fiction and uniqueness rules
- Fictional companies, people, plans and street names only. No real brands or services (e.g. no WhatsApp, Google, iPhone, Bit, Netflix, Maccabi, Clalit, Bezeq, Microsoft, Windows, Apple, El Al, Booking).
- Across all 128 cases, never reuse a person's name, company, plan or plot. Each case has its own company.
- Also never reuse a person's name, company, plan or plot from the existing cases you are given (the earlier dataset). They are listed in the request when available.
- Before writing each chunk, check the earlier chunks in this conversation so you don't repeat anything.
- Keep the facts consistent: dates must fit the story, and any amounts that should add up must add up.

## Self-check for every chunk (fix anything that fails)
1. The IDs continue the sequence correctly, the domain values are right, and the keys are in the right order.
2. No ASCII " and no curly quotes inside any string value.
3. Every history line starts with "לקוח: " or "נציג: ", there are 4–8 turns, and the first turn is the customer's.
4. Every doc is 120–250 words, and totals match the pattern for the case's position.
5. Every correct_answer has 1–8 words and is an exact substring of history + doc.
6. Every critical_fact is an exact substring, each case has 8–15 facts, and every answer is covered by a fact.
7. Q3 is answerable only from the history.
8. No person, company or plan repeats anything from earlier chunks or from the existing cases.