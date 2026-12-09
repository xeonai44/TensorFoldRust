//! Whom a question asks about: the user (I, my), the model (you, your) or
//! someone the user knows.
//!
//! Port of `zig/src/server/slide_whom.zig` (204 lines).

use crate::slide_units::{says, DELIMITERS};

/// The words of a text between the unit delimiters.
fn delimited(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| c.is_ascii() && DELIMITERS.contains(&(c as u8)))
        .filter(|t| !t.is_empty())
}

/// ASCII case-insensitive find.
fn find_ignore_case(text: &str, needle: &str) -> Option<usize> {
    let low = text.to_ascii_lowercase();
    low.find(&needle.to_ascii_lowercase())
}

/// ASCII case-insensitive prefix.
fn starts_ignore_case(text: &str, prefix: &str) -> bool {
    text.len() >= prefix.len() && text[..prefix.len()].eq_ignore_ascii_case(prefix)
}

/// Whether a question asks yes or no of the user's own life (Is it blue?
/// Do I like it?), not "Do you remember...?" (upstream slide_whom.zig:9
/// yesNo).
pub fn yes_no(question: &str) -> bool {
    const VERBS: [&str; 16] = [
        "is", "are", "am", "was", "were", "do", "does", "did", "have", "has", "had", "can",
        "could", "will", "would", "should",
    ];
    let mut it = delimited(question);
    let Some(first) = it.next() else {
        return false;
    };
    let Some(second) = it.next() else {
        return false;
    };
    for v in VERBS {
        if first.eq_ignore_ascii_case(v) {
            return !second.eq_ignore_ascii_case("you");
        }
    }
    false
}

/// I and my (and Polish first-person verbs) in Polish, German, French,
/// Spanish, Italian, Portuguese and Dutch (upstream slide_whom.zig:19
/// own_words).
pub const OWN_WORDS: [&str; 54] = [
    "mój", "moja", "moje", "mojego", "mojej", "moim", "moją", "moi", "mnie", "nasz", "nasza",
    "nasze", "naszego", "jestem", "mam", "lubię", "mieszkam", "pracuję", "ich", "mein", "meine",
    "meinen", "meinem", "meiner", "mir", "mich", "wir", "unser", "unsere", "moi", "nous", "notre",
    "yo", "mis", "mío", "mía", "nosotros", "nuestro", "nuestra", "mio", "miei", "noi", "nostro",
    "nostra", "meu", "minha", "meus", "nós", "nosso", "nossa", "ik", "mijn", "mij", "wij",
];

/// Whether `word` is I, my or we in one of those languages (upstream
/// slide_whom.zig:22 ownWord).
pub fn own_word(word: &str) -> bool {
    OWN_WORDS.iter().any(|f| word.eq_ignore_ascii_case(f))
}

/// I and we (and Polish first-person verbs) in English and those
/// languages: the user doing what a phrase says (upstream slide_whom.zig:28
/// user_words).
const USER_WORDS: [&str; 25] = [
    "i", "i'm", "i've", "i'd", "we", "we're", "we've", "ja", "jestem", "mam", "lubię", "mieszkam",
    "pracuję", "ich", "wir", "je", "nous", "yo", "nosotros", "io", "noi", "eu", "nós", "ik", "wij",
];

/// Whether a phrase opens with the user as its subject ("I live in
/// Bristol"), not with something of theirs ("My dog") (upstream
/// slide_whom.zig:31 userOpens).
pub fn user_opens(phrase: &str) -> bool {
    let Some(first) = delimited(phrase).next() else {
        return false;
    };
    USER_WORDS.iter().any(|w| first.eq_ignore_ascii_case(w))
}

/// Whether a question is still the user's own: it says I or my, never your,
/// and you only once ("Do you remember") (upstream slide_whom.zig:39
/// firstPerson).
pub fn first_person(question: &str) -> bool {
    let mut mine = false;
    let mut you: usize = 0;
    for w in delimited(question) {
        for f in ["i", "my", "me", "mine", "our", "we", "us", "i'm", "i've"] {
            mine = mine || w.eq_ignore_ascii_case(f);
        }
        mine = mine || own_word(w);
        for f in ["your", "yours", "yourself", "you're", "you've"] {
            if w.eq_ignore_ascii_case(f) {
                return false;
            }
        }
        you += usize::from(w.eq_ignore_ascii_case("you"));
    }
    // Japanese writes no spaces: the speaker's own words for I and the
    // listener's possessive, found anywhere
    for f in ["私", "わたし", "僕", "ぼく", "俺", "おれ", "自分", "あたし"] {
        mine = mine || question.contains(f);
    }
    for f in ["あなたの", "君の", "きみの"] {
        if question.contains(f) {
            return false;
        }
    }
    mine && you <= 1
}

/// Whether a question is about the model itself (you, your): no fact the
/// user tells answers it (upstream slide_whom.zig:56 toModel).
pub fn to_model(question: &str) -> bool {
    delimited(question).any(|w| w.eq_ignore_ascii_case("you") || w.eq_ignore_ascii_case("your"))
}

/// The question asked of the model instead (my as your, I as you), or None
/// when nothing in it is first person (upstream slide_whom.zig:63
/// addressed).
pub fn addressed(question: &str) -> Option<String> {
    const SWAPS: [(&str, &str); 10] = [
        ("my", "your"),
        ("i", "you"),
        ("me", "you"),
        ("mine", "yours"),
        ("our", "your"),
        ("we", "you"),
        ("us", "you"),
        ("myself", "yourself"),
        ("i'm", "you're"),
        ("i've", "you've"),
    ];
    let mut out = String::new();
    let mut swapped = false;
    let mut at: usize = 0;
    let bytes = question.as_bytes();
    while at < question.len() {
        let mut end = at;
        while end < question.len() && (bytes[end].is_ascii_alphabetic() || bytes[end] == b'\'') {
            end += 1;
        }
        if end == at {
            let ch = question[at..].chars().next().expect("in bounds");
            out.push(ch);
            at += ch.len_utf8();
            continue;
        }
        let word = &question[at..end];
        let to = SWAPS
            .iter()
            .find(|(from, _)| word.eq_ignore_ascii_case(from))
            .map(|(_, to)| *to);
        if let Some(t) = to {
            swapped = true;
            let first_person = (word.as_bytes()[0] as char).eq_ignore_ascii_case(&'i');
            let upper = word.as_bytes()[0].is_ascii_uppercase() && (at == 0 || !first_person);
            if upper {
                out.push(t.as_bytes()[0].to_ascii_uppercase() as char);
            } else {
                out.push(t.as_bytes()[0] as char);
            }
            out.push_str(&t[1..]);
        } else {
            out.push_str(word);
        }
        at = end;
    }
    if !swapped {
        return None;
    }
    // the verb follows its new subject: "am I" asked of the model is "are you"
    let mut text = out;
    for (from, to) in [
        ("am you", "are you"),
        ("Am you", "Are you"),
        ("you am", "you are"),
        ("was you", "were you"),
        ("Was you", "Were you"),
        ("you was", "you were"),
    ] {
        text = text.replace(from, to);
    }
    Some(text)
}

/// People a user speaks of as "my X" (upstream slide_whom.zig:99 people).
const PEOPLE: [&str; 19] = [
    "sister", "brother", "sis", "bro", "mother", "father", "mum", "mom", "dad", "friend", "wife",
    "husband", "partner", "son", "daughter", "boss", "colleague", "neighbo", "neighbor",
];

/// Whether `question` asks about someone `fact` never names (he, she, my
/// sister): such a fact never answers it (upstream slide_whom.zig:102
/// someoneElse).
pub fn someone_else(fact: &str, question: &str) -> bool {
    const PRONOUNS: [&str; 13] = [
        "he", "his", "him", "she", "her", "hers", "they", "their", "them", "theirs", "he's",
        "she's", "they're",
    ];
    let mut mine = false; // the word before was "my"
    for w in delimited(question) {
        for p in PRONOUNS {
            if w.eq_ignore_ascii_case(p) && !says(fact, p) {
                return true;
            }
        }
        if mine {
            for p in PEOPLE {
                if starts_ignore_case(w, p) && find_ignore_case(fact, p).is_none() {
                    return true;
                }
            }
        }
        mine = w.eq_ignore_ascii_case("my");
    }
    false
}

/// The question asked about someone the user knows (my X as my sister's X,
/// do I as does my sister), or None if neither (upstream slide_whom.zig:115
/// about).
pub fn about(question: &str, who: &str) -> Option<String> {
    const TURNS: [(&str, &str); 10] = [
        ("do", "does"),
        ("am", "is"),
        ("have", "has"),
        ("did", "did"),
        ("was", "was"),
        ("can", "can"),
        ("will", "will"),
        ("would", "would"),
        ("should", "should"),
        ("could", "could"),
    ];
    let mut at: usize = 0;
    let mut last: Option<(usize, usize)> = None; // the word before this one
    let bytes = question.as_bytes();
    while at < question.len() {
        let mut end = at;
        while end < question.len() && (bytes[end].is_ascii_alphabetic() || bytes[end] == b'\'') {
            end += 1;
        }
        if end == at {
            at += 1;
            continue;
        }
        let word = &question[at..end];
        if word.eq_ignore_ascii_case("my") {
            let next = question[end..].trim_start_matches(' ');
            for p in PEOPLE {
                if starts_ignore_case(next, p) {
                    return None;
                }
            }
            return Some(format!("{} {who}'s{}", &question[..end], &question[end..]));
        }
        if word == "I" {
            if let Some((l0, l1)) = last {
                if let Some(t) = TURNS
                    .iter()
                    .find(|(from, _)| question[l0..l1].eq_ignore_ascii_case(from))
                {
                    let upper = question.as_bytes()[l0].is_ascii_uppercase();
                    let verb = if upper {
                        format!(
                            "{}{}",
                            t.1.as_bytes()[0].to_ascii_uppercase() as char,
                            &t.1[1..]
                        )
                    } else {
                        t.1.to_string()
                    };
                    return Some(format!(
                        "{}{} my {}{}",
                        &question[..l0],
                        verb,
                        who,
                        &question[end..]
                    ));
                }
            }
        }
        last = Some((at, end));
        at = end;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_question_about_the_user_asked_of_the_model_instead() {
        // upstream slide_whom.zig:143's test
        assert_eq!(
            addressed("What is my favourite film?").unwrap(),
            "What is your favourite film?"
        );
        assert_eq!(
            addressed("Which film do I like most?").unwrap(),
            "Which film do you like most?"
        );
        assert_eq!(
            addressed("My sister, what is she called?").unwrap(),
            "Your sister, what is she called?"
        );
        assert!(addressed("What is the capital of France?").is_none());
        assert_eq!(
            addressed("Which colour am I into?").unwrap(),
            "Which colour are you into?"
        );
    }

    #[test]
    fn a_question_about_the_user_asked_about_someone_they_know_instead() {
        // upstream slide_whom.zig:155's test
        assert_eq!(
            about("What's my favourite colour?", "sister").unwrap(),
            "What's my sister's favourite colour?"
        );
        assert_eq!(
            about("My car, what colour is it?", "friend").unwrap(),
            "My friend's car, what colour is it?"
        );
        assert_eq!(
            about("Which colour do I like?", "sister").unwrap(),
            "Which colour does my sister like?"
        );
        assert_eq!(about("Do I have a car?", "friend").unwrap(), "Does my friend have a car?");
        assert!(about("Where do you live?", "sister").is_none());
        assert!(about("What is my sister's name?", "brother").is_none());
    }

    #[test]
    fn a_question_about_someone_a_fact_never_speaks_of() {
        // upstream slide_whom.zig:168's test
        assert!(someone_else("I like blue.", "Which colour is his favourite?"));
        assert!(someone_else("I like blue.", "What colour does my sister like?"));
        assert!(someone_else("My dog is called Ginger.", "What is my brother's dog called?"));
        assert!(!someone_else("I like blue.", "What colour do I like?"));
        assert!(!someone_else("My sister is called Ana.", "What is my sister's name?"));
        assert!(!someone_else(
            "My sister is called Ana; she lives in Leeds.",
            "Where does she live?"
        ));
    }

    #[test]
    fn a_yes_or_no_question_about_the_user_not_one_asking_the_model_to_recall() {
        // upstream slide_whom.zig:177's test
        assert!(yes_no("Is blue my favourite colour?"));
        assert!(yes_no("Do I like blue?"));
        assert!(!yes_no("Do you remember which colour I like?"));
        assert!(!yes_no("What colour do I like?"));
    }

    #[test]
    fn a_rewritten_question_still_asks_about_the_user() {
        // upstream slide_whom.zig:184's test
        assert!(first_person("Do you remember which colour I like?"));
        assert!(first_person("Do you know my favourite colour?"));
        assert!(!first_person("Do you know which colour you like?"));
        assert!(!first_person("Do you remember which colour is your favourite?"));
    }

    #[test]
    fn a_phrase_opens_with_the_user_or_with_something_of_theirs() {
        // upstream slide_whom.zig:191's test
        assert!(user_opens("I live in Bristol"));
        assert!(user_opens("I'm allergic to peanuts"));
        assert!(user_opens("Mieszkam w Gdańsku"));
        assert!(!user_opens("My sister"));
        assert!(!user_opens("Our company's warehouse robot"));
        assert!(!user_opens("Ines Calloway"));
    }

    #[test]
    fn a_japanese_question_is_the_users_own_when_it_says_i_never_when_it_says_your() {
        // upstream slide_whom.zig:200's test
        assert!(first_person("私の好きな食べ物を覚えていますか？"));
        assert!(first_person("僕の犬の名前は何？"));
        assert!(!first_person("あなたの好きな食べ物は何ですか？"));
    }
}
