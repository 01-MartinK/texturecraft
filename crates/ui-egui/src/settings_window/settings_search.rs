//! The Settings window's search: which settings a query names, forgiving a typo or two, and the
//! page and section captions above the settings it keeps.

use craft_i18n::Folder;
use egui::{RichText, Ui};

use crate::i18n::tr;
use crate::theme::caption;

/// A typed query against the names of settings; an empty query keeps every setting.
pub(crate) struct SettingsSearch {
    words: Words,
    /// The page and section being drawn, as untranslated keys; their names keep every setting under them.
    page: Option<&'static str>,
    section: Option<&'static str>,
    /// Captions not drawn yet: a caption shows only above a setting the query keeps.
    page_pending: bool,
    section_pending: bool,
    /// Whether the last setting asked about was kept, so a note under it follows it.
    last_kept: bool,
    kept: usize,
}

impl SettingsSearch {
    /// The search for `query`, folded for the current UI language.
    pub(crate) fn new(query: &str) -> SettingsSearch {
        SettingsSearch {
            words: Words::new(&Folder::new(crate::i18n::current().code), query),
            page: None,
            section: None,
            page_pending: false,
            section_pending: false,
            last_kept: true,
            kept: 0,
        }
    }

    /// Whether a query narrows the settings.
    pub(crate) fn active(&self) -> bool {
        !self.words.words.is_empty()
    }

    /// The settings the query kept so far.
    pub(crate) fn kept(&self) -> usize {
        self.kept
    }

    /// The settings of page `label` follow; its caption shows above the first one the query keeps.
    pub(crate) fn page(&mut self, label: &'static str) {
        self.page = Some(label);
        self.section = None;
        self.page_pending = self.active();
        self.section_pending = false;
    }

    /// The settings of section `title` follow. Without a query the caption shows now; with one, above the first
    /// setting the query keeps.
    pub(crate) fn section(&mut self, ui: &mut Ui, title: &'static str) {
        self.section = Some(title);
        if self.active() {
            self.section_pending = true;
        } else {
            draw_section(ui, title);
        }
    }

    /// Whether the setting named by any of `names` shows, drawing the captions above it first. A setting shows
    /// when the query matches one of its names, its section's title or its page's name.
    pub(crate) fn keep(&mut self, ui: &mut Ui, names: &[&str]) -> bool {
        if !self.active() {
            return true;
        }

        let headings = self.section.into_iter().chain(self.page).map(tr);
        self.last_kept = names.iter().copied().chain(headings).any(|name| self.words.matches(name));
        if !self.last_kept {
            return false;
        }

        if std::mem::take(&mut self.page_pending)
            && let Some(page) = self.page
        {
            if self.kept > 0 {
                ui.add_space(14.0);
            }
            ui.label(RichText::new(tr(page)).heading());
        }
        if std::mem::take(&mut self.section_pending)
            && let Some(section) = self.section
        {
            draw_section(ui, section);
        }
        self.kept += 1;
        true
    }

    /// Whether a note under the last setting shows: always without a query, else when that setting showed.
    pub(crate) fn follows(&self) -> bool {
        self.last_kept
    }
}

/// A section caption with the space above it.
pub(super) fn draw_section(ui: &mut Ui, title: &str) {
    ui.add_space(10.0);
    ui.label(caption(tr(title)));
    ui.add_space(2.0);
}

/// The folded words of a query; a name matches when it holds every word, each word allowed a typo or two by its
/// length.
struct Words {
    folder: Folder,
    words: Vec<Vec<char>>,
}

impl Words {
    fn new(folder: &Folder, query: &str) -> Words {
        let folded = folder.fold(query);
        let words = folded.as_str().split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(|word| word.chars().collect()).collect();
        Words { folder: *folder, words }
    }

    fn matches(&self, name: &str) -> bool {
        let folded = self.folder.fold(name);
        let name = folded.as_str();
        let name_words: Vec<Vec<char>> =
            name.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(|word| word.chars().collect()).collect();
        self.words.iter().all(|word| {
            let allowed = typos_allowed(word.len());
            name.contains(&word.iter().collect::<String>()) || name_words.iter().any(|name_word| starts_like(name_word, word, allowed))
        })
    }
}

/// The typos a query word of `len` characters may hold: none in a short word, where one would match unrelated
/// names, two in a long one.
fn typos_allowed(len: usize) -> usize {
    match len {
        0..=3 => 0,
        4..=7 => 1,
        _ => 2,
    }
}

/// Whether `word` starts with `query` give or take `allowed` typos (a letter wrong, missing, extra or two letters
/// swapped), so a query can stop part way through a word.
fn starts_like(word: &[char], query: &[char], allowed: usize) -> bool {
    if allowed == 0 {
        return word.starts_with(query);
    }
    let shortest = query.len().saturating_sub(allowed).max(1);
    let longest = (query.len() + allowed).min(word.len());
    (shortest..=longest).any(|len| word.get(..len).is_some_and(|prefix| typos(prefix, query) <= allowed))
}

/// The typos between `a` and `b`: letters replaced, inserted or removed, and neighbours swapped (optimal string
/// alignment distance).
fn typos(a: &[char], b: &[char]) -> usize {
    let width = b.len() + 1;
    let mut rows = vec![0usize; (a.len() + 1) * width];
    let at = |i: usize, j: usize| i * width + j;
    for i in 0..=a.len() {
        rows[at(i, 0)] = i;
    }
    for j in 0..=b.len() {
        rows[at(0, j)] = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut best = (rows[at(i - 1, j)] + 1).min(rows[at(i, j - 1)] + 1).min(rows[at(i - 1, j - 1)] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                best = best.min(rows[at(i - 2, j - 2)] + 1);
            }
            rows[at(i, j)] = best;
        }
    }
    rows[at(a.len(), b.len())]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches(query: &str, name: &str) -> bool {
        Words::new(&Folder::new("en"), query).matches(name)
    }

    #[test]
    fn a_query_matches_names_that_hold_its_words_despite_typos() {
        assert!(matches("keyboard", "Show keyboard helper"));
        assert!(matches("KEYB", "Show keyboard helper"), "case and an unfinished word still match");
        assert!(matches("helper keyboard", "Show keyboard helper"), "words match in any order");
        assert!(matches("langauge", "Language"), "swapped letters are a typo");
        assert!(matches("autosve", "Autosave every"), "a missing letter is a typo");
        assert!(matches("raytraycing", "Enable GPU raytracing"));
        assert!(matches("café", "Cafe"), "accents fold");

        assert!(!matches("gpu", "Max CPU threads for work"), "a short word allows no typo");
        assert!(!matches("keyboard zoom", "Show keyboard helper"), "every word must match");
        assert!(!matches("wheel", "Undo history steps"));
    }
}
