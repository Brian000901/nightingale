use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tracing::{info, warn};
use ts_rs::TS;
use unicode_normalization::UnicodeNormalization;

use crate::analyzer::{
    enqueue_one, is_usdx_song, mark_stems_only, prepare_lrc_no_stems, update_song_analyzed,
};
use crate::cache::CacheDir;
use crate::library_db;
use crate::lrc::{self, ParsedLrc};
use crate::song::{Song, SongOrigin, TranscriptSource, read_transcript_meta};
use crate::usdx::decode_text;

fn default_provider() -> String {
    "lrclib".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct LrclibCandidate {
    #[serde(default = "default_provider")]
    pub provider: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[ts(optional)]
    pub external_id: Option<String>,
    #[serde(default, alias = "trackName")]
    pub track_name: String,
    #[serde(default, alias = "artistName")]
    pub artist_name: String,
    #[serde(default, alias = "albumName")]
    pub album_name: String,
    #[serde(default, alias = "duration")]
    pub duration_secs: f64,
    #[serde(skip_deserializing, default)]
    pub lines: Vec<String>,
    /// Raw LRC (line-level synced lyrics) from LRCLIB or NetEase, when available.
    /// Exposed to the frontend so the editor can offer timed lyrics without alignment.
    /// `alias` (not `rename`) so it deserializes from LRCLIB's `syncedLyrics`
    /// but still serializes as `synced_lyrics` for the frontend type.
    #[serde(default, alias = "syncedLyrics")]
    pub synced_lyrics: Option<String>,
    #[serde(default, rename = "plainLyrics", skip_serializing)]
    #[ts(skip)]
    plain_lyrics: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct LyricsFile {
    pub lines: Vec<String>,
    /// Per-line time windows from line-timed LRC, parallel to `lines`. When
    /// present, alignment only places each line's words inside its window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[ts(optional)]
    pub windows: Option<Vec<LineWindow>>,
}

/// Start and end of a lyric line, in seconds on the original-tempo timeline.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct LineWindow {
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum SidecarLrcKind {
    Lrc,
    Elrc,
}

impl SidecarLrcKind {
    fn rank(self) -> u8 {
        match self {
            Self::Lrc => 0,
            Self::Elrc => 1,
        }
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Lrc => "lrc",
            Self::Elrc => "elrc",
        }
    }
}

/// An `.lrc` / `.elrc` file found next to a local song's audio. `file_name` is
/// the bare basename so the UI can say which file was picked without ever
/// receiving a directory.
#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct SidecarLrc {
    pub text: String,
    pub file_name: String,
    pub kind: SidecarLrcKind,
}

const SIDECAR_LRC_MAX_BYTES: u64 = 1024 * 1024;

// Matching is intentionally separate from transport: broad searches may return
// unrelated tracks, which are useful for the manual picker but unsafe for ASR alignment.
#[derive(Debug)]
struct LrclibHints {
    titles: Vec<String>,
    artists: Vec<String>,
    album: String,
    duration: f64,
}

/// Lightweight Traditional -> Simplified Chinese character folding for song/artist
/// matching and NetEase search queries (no external native dictionary required).
pub(crate) fn to_simplified_chinese(text: &str) -> String {
    text.chars().map(trad_to_simp_char).collect()
}

fn trad_to_simp_char(c: char) -> char {
    match c {
        '愛' => '爱', '夢' => '梦', '聽' => '听', '說' => '说', '時' => '时', '間' => '间',
        '離' => '离', '別' => '别', '願' => '愿', '風' => '风', '雲' => '云', '煙' => '烟',
        '淚' => '泪', '飛' => '飞', '紅' => '红', '藍' => '蓝', '燈' => '灯', '畫' => '画',
        '書' => '书', '寫' => '写', '聲' => '声', '響' => '响', '樂' => '乐', '詞' => '词',
        '華' => '华', '國' => '国', '語' => '语', '東' => '东', '亞' => '亚', '臺' => '台',
        '灣' => '湾', '廣' => '广', '粵' => '粤', '陳' => '陈', '張' => '张', '劉' => '刘',
        '黃' => '黄', '楊' => '杨', '趙' => '赵', '吳' => '吴', '孫' => '孙', '馬' => '马',
        '許' => '许', '鄧' => '邓', '鄭' => '郑', '謝' => '谢', '韓' => '韩', '蕭' => '萧',
        '葉' => '叶', '蘇' => '苏', '盧' => '卢', '蔣' => '蒋', '鍾' => '钟', '羅' => '罗',
        '溫' => '温', '莊' => '庄', '嚴' => '严', '傑' => '杰', '倫' => '伦', '偉' => '伟',
        '達' => '达', '麗' => '丽', '靜' => '静', '潔' => '洁', '歡' => '欢', '慶' => '庆',
        '寶' => '宝', '貝' => '贝', '靈' => '灵', '點' => '点', '線' => '线', '體' => '体',
        '頭' => '头', '發' => '发', '髮' => '发', '開' => '开', '關' => '关', '門' => '门',
        '問' => '问', '題' => '题', '長' => '长', '遠' => '远', '進' => '进', '過' => '过',
        '還' => '还', '這' => '这', '個' => '个', '們' => '们', '為' => '为', '無' => '无',
        '與' => '与', '從' => '从', '來' => '来', '對' => '对', '錯' => '错', '會' => '会',
        '讓' => '让', '給' => '给', '請' => '请', '見' => '见', '親' => '亲', '戀' => '恋',
        '傷' => '伤', '難' => '难', '獨' => '独', '單' => '单', '雙' => '双', '兩' => '两',
        '萬' => '万', '億' => '亿', '歲' => '岁', '幾' => '几', '裏' => '里', '裡' => '里',
        '邊' => '边', '際' => '际', '陽' => '阳', '陰' => '阴', '電' => '电', '車' => '车',
        '鳥' => '鸟', '魚' => '鱼', '龍' => '龙', '鳳' => '凤', '櫻' => '樱', '樹' => '树',
        '蘭' => '兰', '蓮' => '莲', '歸' => '归', '終' => '终', '結' => '结', '緣' => '缘',
        '約' => '约', '記' => '记', '憶' => '忆', '懷' => '怀', '覺' => '觉', '彈' => '弹',
        '劍' => '剑', '俠' => '侠', '戰' => '战', '勝' => '胜', '敗' => '败', '氣' => '气',
        '勢' => '势', '熱' => '热', '涼' => '凉', '輕' => '轻', '淺' => '浅', '滿' => '满',
        '虛' => '虚', '實' => '实', '舊' => '旧', '總' => '总', '跡' => '迹', '蹟' => '迹',
        '運' => '运', '場' => '场', '劇' => '剧', '戲' => '戏', '視' => '视', '頻' => '频',
        '網' => '网', '絡' => '络', '訊' => '讯', '號' => '号', '碼' => '码', '機' => '机',
        '鐵' => '铁', '銀' => '银', '銅' => '铜', '鑽' => '钻', '鏡' => '镜', '錶' => '表',
        '環' => '环', '節' => '节', '壽' => '寿', '寧' => '宁', '燦' => '灿', '爛' => '烂',
        '輝' => '辉', '閃' => '闪', '爍' => '烁', '飄' => '飘', '蕩' => '荡', '揚' => '扬',
        '躍' => '跃', '馳' => '驰', '趕' => '赶', '尋' => '寻', '覓' => '觅', '變' => '变',
        '轉' => '转', '換' => '换', '動' => '动', '搖' => '摇', '滾' => '滚', '調' => '调',
        '譜' => '谱', '韻' => '韵', '詩' => '诗', '頁' => '页', '錄' => '录', '輯' => '辑',
        '專' => '专', '選' => '选', '樣' => '样', '種' => '种', '類' => '类', '區' => '区',
        '處' => '处', '館' => '馆', '園' => '园', '橋' => '桥', '樓' => '楼', '閣' => '阁',
        '宮' => '宫', '廟' => '庙', '島' => '岛', '峽' => '峡', '漢' => '汉', '濤' => '涛',
        '瀾' => '澜', '霧' => '雾', '凍' => '冻', '晝' => '昼', '曉' => '晓', '紀' => '纪',
        '歷' => '历', '傳' => '传', '話' => '话', '談' => '谈', '論' => '论', '評' => '评',
        '訴' => '诉', '認' => '认', '識' => '识', '瞭' => '了', '釋' => '释', '證' => '证',
        '確' => '确', '決' => '决', '斷' => '断', '絕' => '绝', '續' => '续', '繼' => '继',
        '擁' => '拥', '牽' => '牵', '掛' => '挂', '捨' => '舍', '棄' => '弃', '遺' => '遗',
        '悅' => '悦', '醜' => '丑', '惡' => '恶', '純' => '纯', '淨' => '净', '濁' => '浊',
        '亂' => '乱', '雜' => '杂', '簡' => '简', '險' => '险', '驚' => '惊', '嚇' => '吓',
        '懼' => '惧', '堅' => '坚', '強' => '强', '軟' => '软', '剛' => '刚', '瘋' => '疯',
        '癲' => '癫', '癡' => '痴', '塵' => '尘', '燼' => '烬', '燒' => '烧', '滅' => '灭',
        '燭' => '烛', '組' => '组', '隊' => '队', '團' => '团', '圓' => '圆', '殘' => '残',
        '縫' => '缝', '補' => '补', '復' => '复', '癒' => '愈', '顏' => '颜', '繪' => '绘',
        '圖' => '图', '筆' => '笔', '紙' => '纸', '箋' => '笺', '郵' => '邮', '鄉' => '乡',
        '侶' => '侣', '義' => '义', '禮' => '礼', '態' => '态', '舉' => '举', '業' => '业',
        '務' => '务', '職' => '职', '責' => '责', '擔' => '担', '當' => '当', '應' => '应',
        '該' => '该', '須' => '须', '準' => '准', '備' => '备', '預' => '预', '計' => '计',
        '劃' => '划', '數' => '数', '統' => '统', '報' => '报', '據' => '据', '驗' => '验',
        '試' => '试', '測' => '测', '價' => '价', '錢' => '钱', '幣' => '币', '買' => '买',
        '賣' => '卖', '貨' => '货', '貿' => '贸', '廠' => '厂', '產' => '产', '質' => '质',
        '標' => '标', '規' => '规', '則' => '则', '條' => '条', '協' => '协', '議' => '议',
        '廳' => '厅', '簾' => '帘', '鈴' => '铃', '謠' => '谣', '觀' => '观', '眾' => '众',
        '賞' => '赏', '讚' => '赞', '嘆' => '叹', '現' => '现',
        _ => c,
    }
}

fn fold_kana(c: char) -> char {
    if ('\u{30A1}'..='\u{30F6}').contains(&c) {
        char::from_u32(c as u32 - 0x60).unwrap_or(c)
    } else {
        c
    }
}

fn match_key(text: &str) -> String {
    text.nfkc()
        .map(trad_to_simp_char)
        .map(fold_kana)
        .flat_map(char::to_lowercase)
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// Detects cover / tribute / karaoke-remake versions so they are not matched
/// automatically for an original track (unless the query itself asks for a cover).
pub(crate) fn is_cover_version(title: &str, artist: &str, album: &str) -> bool {
    let combined = format!("{title} {artist} {album}").to_lowercase();
    let simp = to_simplified_chinese(&combined);
    const COVER_MARKERS: &[&str] = &[
        "cover",
        "covered by",
        "翻唱",
        "歌ってみた",
        "tribute",
        "karaoke version",
        "piano cover",
        "acoustic cover",
        "instrumental cover",
        "made famous by",
    ];
    COVER_MARKERS.iter().any(|m| simp.contains(m))
}

fn trim_title(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || "-–—|｜:：\"'「」『』《》【】[]()（）".contains(c))
}

fn push_title(titles: &mut Vec<String>, title: &str) {
    let title = trim_title(title);
    let key = match_key(title);
    if !key.is_empty() && !titles.iter().any(|old| match_key(old) == key) {
        titles.push(title.to_owned());
    }
}

fn video_decoration(text: &str) -> bool {
    let key = match_key(text);
    ["official", "musicvideo", "lyricvideo", "lyrics", "officialaudio", "mv", "pv",
        "visualizer", "完整版", "官方", "歌詞", "歌词", "字幕", "影像版", "4k", "1080p"]
        .iter().any(|tag| key == *tag
            || (tag.len() > 2 && (key.starts_with(*tag) || key.ends_with(*tag))))
        || matches!(key.as_str(), "officialmv" | "officialpv" | "mv完整版" | "pv完整版")
}

// Only strip known video decorations, not meaningful version names (live,
// acoustic, remix, etc.). Quoted titles often follow a series or channel tag.
fn clean_video_title(input: &str) -> String {
    let mut title = input.trim().to_owned();
    loop {
        let mut changed = false;
        for (open, close) in [('(', ')'), ('[', ']'), ('【', '】'), ('（', '）')] {
            if title.ends_with(close)
                && let Some(start) = title.rfind(open)
            {
                let inner = &title[start + open.len_utf8()..title.len() - close.len_utf8()];
                if video_decoration(inner) {
                    title.truncate(start);
                    title = title.trim().to_owned();
                    changed = true;
                    break;
                }
            }
        }
        if !changed { break; }
    }
    // yt-dlp titles sometimes have no brackets around a trailing MV label.
    for suffix in [" official music video", " official video", " official mv", " official pv",
        " lyric video", " official audio", " mv", " pv", " 官方完整版", " PV完整版", " MV完整版"]
    {
        let suffix_lower = suffix.to_ascii_lowercase();
        if title.to_ascii_lowercase().ends_with(suffix_lower.as_str()) {
            title.truncate(title.len() - suffix.len());
            break;
        }
    }
    title.trim().to_owned()
}

fn version_label(text: &str) -> bool {
    let key = match_key(text);
    ["live", "remix", "acoustic", "cover", "instrumental", "remaster", "version",
        "現場", "现场", "翻唱", "伴奏", "混音", "純音樂", "纯音乐"]
        .iter().any(|tag| key.starts_with(*tag) || key.ends_with(*tag))
}

fn artist_parts(artist: &str) -> Vec<String> {
    let stripped = artist.trim().strip_suffix(" - Topic").unwrap_or(artist.trim());
    if stripped.is_empty() || stripped.eq_ignore_ascii_case("Unknown Artist") {
        return Vec::new();
    }
    let separated = stripped.replace(" feat. ", "+").replace(" ft. ", "+").replace(" featuring ", "+")
        .replace("  ", "+");
    let mut parts = vec![stripped.to_owned()];
    for part in separated.split(['+', '&', '×', '、', ',']) {
        let part = part.trim();
        if !part.is_empty() && !parts.iter().any(|old| match_key(old) == match_key(part)) {
            parts.push(part.to_owned());
        }
    }
    parts
}

impl LrclibHints {
    fn new(title: &str, artist: &str, album: &str, duration: f64, online: bool) -> Self {
        let mut titles = Vec::new();
        let mut artists = artist_parts(artist);
        if online {
            let cleaned = clean_video_title(title);
            // Prefer a clearly delimited song title such as 【series】「song」.
            for (open, close) in [('「', '」'), ('『', '』'), ('《', '》')] {
                if let Some((_, rest)) = cleaned.split_once(open)
                    && let Some((name, _)) = rest.split_once(close)
                {
                    push_title(&mut titles, name);
                }
            }
            let mut untagged = cleaned.as_str();
            // A leading video category/series tag is not part of the song title.
            if untagged.starts_with('【')
                && let Some((_, rest)) = untagged.split_once('】')
                && !rest.trim().is_empty()
            {
                untagged = rest.trim();
            }
            let has_han = untagged.chars().any(|c| ('\u{3400}'..='\u{9fff}').contains(&c));
            let split = untagged.replace(" - ", "｜").replace(" – ", "｜")
                .replace(" — ", "｜").replace(" | ", "｜").replace(" —", "｜");
            let split = if has_han { split.replace('-', "｜") } else { split };
            let parts: Vec<_> = split.split('｜').map(str::trim)
                .filter(|s| !s.is_empty() && !video_decoration(s)).collect();
            if parts.len() >= 2 {
                let reversed = parts.len() == 2 && artists.iter().any(|a| match_key(a) == match_key(parts[1]));
                if reversed {
                    push_title(&mut titles, parts[0]);
                } else if parts.len() == 2 && version_label(parts[1]) {
                    // Preserve a genuine alternate recording/version.
                    push_title(&mut titles, untagged);
                } else {
                    // Common form: artist - title (or series - title).
                    push_title(&mut titles, &parts[1..].join(" - "));
                    for a in artist_parts(parts[0]) {
                        if !artists.iter().any(|old| match_key(old) == match_key(&a)) {
                            artists.push(a);
                        }
                    }
                }
            } else if let Some(part) = parts.first() {
                push_title(&mut titles, part);
            }
            push_title(&mut titles, untagged);
            push_title(&mut titles, &cleaned);
        }
        push_title(&mut titles, title);
        Self { titles, artists, album: album.to_owned(), duration }
    }

    fn from_song(song: &Song) -> Self {
        Self::new(&song.title, &song.artist, &song.album, song.duration_secs,
            matches!(&song.origin, SongOrigin::OnlineVideo { .. }))
    }

    fn artist_matches(&self, artist: &str) -> bool {
        let parts = artist_parts(artist);
        self.artists.iter().any(|hint| {
            let key = match_key(hint);
            key.chars().count() >= 2 && parts.iter().any(|part| match_key(part) == key)
        })
    }

    fn title_similarity(&self, title: &str) -> u32 {
        let key = match_key(title);
        self.titles.iter().map(|hint| similarity(&match_key(hint), &key)).max().unwrap_or(0)
    }

    fn score(&self, result: &LrclibCandidate) -> i64 {
        let title = i64::from(self.title_similarity(&result.track_name)) * 1000;
        let artist = if self.artist_matches(&result.artist_name) { 15_000 } else { 0 };
        let album = if !self.album.is_empty() && match_key(&self.album) == match_key(&result.album_name) { 500 } else { 0 };
        let delta = (result.duration_secs - self.duration).abs();
        let duration = if delta.is_finite() { (5000.0 - delta * 100.0).max(0.0) as i64 } else { 0 };
        title + artist + album + duration
    }

    fn song_requests_cover(&self) -> bool {
        self.titles.iter().any(|t| is_cover_version(t, "", ""))
            || self.artists.iter().any(|a| is_cover_version("", a, ""))
            || is_cover_version("", "", &self.album)
    }

    fn acceptable(&self, result: &LrclibCandidate) -> bool {
        // Reject cover versions unless the user's song itself is a cover.
        if !self.song_requests_cover()
            && is_cover_version(&result.track_name, &result.artist_name, &result.album_name)
        {
            return false;
        }
        // Similar titles may appear in the manual picker, but never
        // automatically substitute lyrics from a different song or version.
        if !self.titles.iter().any(|title| match_key(title) == match_key(&result.track_name))
            || !self.duration.is_finite() || self.duration <= 0.0
            || !result.duration_secs.is_finite() || result.duration_secs <= 0.0
        {
            return false;
        }
        let delta = (self.duration - result.duration_secs).abs();
        if self.artist_matches(&result.artist_name) {
            delta <= 30.0
        } else {
            // An MV may be posted by a different channel. Require a strong
            // title and close duration in that case, not just a search hit.
            match_key(&result.track_name).chars().count() >= 4 && delta <= 8.0
        }
    }

    fn best<'a>(&self, results: &'a [LrclibCandidate]) -> Option<&'a LrclibCandidate> {
        let best = results.iter().filter(|r| self.acceptable(r)).max_by_key(|r| self.score(r))?;
        if !self.artist_matches(&best.artist_name) {
            let best_parts = artist_parts(&best.artist_name);
            // Different singers with equally plausible title/duration: leave
            // the choice to the editor rather than align the wrong lyrics.
            if results.iter().any(|r| self.acceptable(r)
                && !artist_parts(&r.artist_name).iter().any(|a| best_parts.iter().any(|b| match_key(a) == match_key(b))))
            {
                return None;
            }
        }
        Some(best)
    }

    fn queries(&self, raw_title: &str, raw_artist: &str) -> Vec<String> {
        let mut urls = Vec::new();
        let mut add = |query: String| {
            if !urls.contains(&query) { urls.push(query); }
        };
        let track = |title: &str| format!("track_name={}", urlencoding::encode(title));
        let known = !raw_artist.trim().is_empty() && !raw_artist.eq_ignore_ascii_case("Unknown Artist");
        if known {
            add(format!("{}&artist_name={}", track(raw_title), urlencoding::encode(raw_artist)));
        }
        if let Some(title) = self.titles.first() {
            let artist = self.artists.get(1).or(self.artists.first());
            if let Some(artist) = artist {
                add(format!("{}&artist_name={}", track(title), urlencoding::encode(artist)));
            }
            // Title-only identifies music even if the channel name is wrong.
            add(track(title));
            add(track(raw_title));
            // Try the next cleaned spelling, then keyword search. CJK titles
            // can differ solely in punctuation (e.g. a middle dot).
            if let Some(next) = self.titles.get(1) {
                add(track(next));
            }
            let keyword: String = if title.chars().any(|c| ('\u{3400}'..='\u{9fff}').contains(&c)) {
                let chars: Vec<_> = title.chars().filter(|c| c.is_alphanumeric()).collect();
                chars.iter().take(chars.len().div_ceil(2).max(2)).copied().collect()
            } else {
                title.to_owned()
            };
            if !keyword.is_empty() {
                add(format!("q={}", urlencoding::encode(&keyword)));
            }
        }
        urls.truncate(6);
        urls
    }
}

fn similarity(left: &str, right: &str) -> u32 {
    if left == right { return if left.is_empty() { 0 } else { 100 }; }
    let a: Vec<_> = left.chars().take(512).collect();
    let b: Vec<_> = right.chars().take(512).collect();
    let max = a.len().max(b.len());
    if max == 0 { return 0; }
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let old = row[j + 1];
            row[j + 1] = (old + 1).min(row[j] + 1).min(diagonal + usize::from(x != y));
            diagonal = old;
        }
    }
    ((max - row[b.len()]) * 100 / max) as u32
}

fn parse_lyric_candidate(mut r: LrclibCandidate) -> Option<LrclibCandidate> {
    r.lines = r.plain_lyrics.as_deref().unwrap_or_default().lines()
        .map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect();
    if r.synced_lyrics.as_deref().is_some_and(|s| s.trim().is_empty()) {
        r.synced_lyrics = None;
    }
    if r.lines.is_empty() && r.synced_lyrics.is_none() { None } else { Some(r) }
}

fn candidate_from_cached(entry: crate::lyrics_cache::CachedLyricPayload) -> Option<LrclibCandidate> {
    let synced_lyrics = entry.synced_lyrics.or(entry.yrc_lyrics);
    let raw = LrclibCandidate {
        provider: entry.provider,
        external_id: entry.external_id,
        track_name: entry.track_name,
        artist_name: entry.artist_name,
        album_name: entry.album_name,
        duration_secs: entry.duration_secs,
        lines: Vec::new(),
        synced_lyrics,
        plain_lyrics: entry.plain_lyrics,
    };
    parse_lyric_candidate(raw)
}

fn cache_candidate_positive(
    cache: &crate::lyrics_cache::PositiveLyricsCache,
    key_hash: &str,
    candidate: &LrclibCandidate,
) {
    let plain = if candidate.lines.is_empty() {
        None
    } else {
        Some(candidate.lines.join("\n"))
    };
    let payload = crate::lyrics_cache::CachedLyricPayload {
        provider: candidate.provider.clone(),
        track_name: candidate.track_name.clone(),
        artist_name: candidate.artist_name.clone(),
        album_name: candidate.album_name.clone(),
        duration_secs: candidate.duration_secs,
        external_id: candidate.external_id.clone(),
        synced_lyrics: candidate.synced_lyrics.clone(),
        plain_lyrics: plain,
        yrc_lyrics: None,
        fetched_at: 0,
        expires_at: 0,
    };
    let _ = cache.put_success(key_hash, payload);
}

fn push_unique_candidate(results: &mut Vec<LrclibCandidate>, candidate: LrclibCandidate) {
    if !results.iter().any(|r| {
        r.provider == candidate.provider
            && r.track_name == candidate.track_name
            && r.artist_name == candidate.artist_name
            && r.album_name == candidate.album_name
            && (r.duration_secs - candidate.duration_secs).abs() < 0.5
            && r.lines == candidate.lines
            && r.synced_lyrics == candidate.synced_lyrics
    }) {
        results.push(candidate);
    }
}

pub(crate) fn lrclib_candidates(song: &Song) -> Vec<LrclibCandidate> {
    let hints = LrclibHints::from_song(song);
    if hints.titles.is_empty() {
        return Vec::new();
    }

    let provider_cache = crate::lyrics_cache::PositiveLyricsCache::new(
        CacheDir::new().lyrics_provider_cache_dir(),
    );
    let primary_title = hints.titles.first().map(String::as_str).unwrap_or(&song.title);
    let primary_artist = hints.artists.first().map(String::as_str).unwrap_or(&song.artist);
    let norm_title = match_key(primary_title);
    let norm_artist = match_key(primary_artist);
    let duration_opt = (song.duration_secs.is_finite() && song.duration_secs > 0.0)
        .then_some(song.duration_secs);

    let lrclib_cache_key =
        crate::lyrics_cache::cache_key_hash("lrclib", &norm_title, &norm_artist, duration_opt);
    let netease_cache_key =
        crate::lyrics_cache::cache_key_hash("netease", &norm_title, &norm_artist, duration_opt);

    let mut results: Vec<LrclibCandidate> = Vec::new();

    // 1. Check positive-only cache for LRCLIB.
    let mut lrclib_hit = false;
    if let Some(cached) = provider_cache.get(&lrclib_cache_key)
        && let Some(cand) = candidate_from_cached(cached)
    {
        info!("[lyrics] Positive cache hit for lrclib: {}", cand.track_name);
        push_unique_candidate(&mut results, cand);
        lrclib_hit = true;
    }

    // 2. Live LRCLIB query on cache miss (never negative-cached on miss/error).
    if !lrclib_hit {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(5)))
            .build();
        let agent = ureq::Agent::new_with_config(config);
        let started = Instant::now();
        let mut live_lrclib: Vec<LrclibCandidate> = Vec::new();
        for query in hints.queries(&song.title, &song.artist) {
            if started.elapsed() >= Duration::from_secs(18) {
                break;
            }
            info!("[lrclib] Searching: {query}");
            let url = format!("https://lrclib.net/api/search?{query}");
            let resp = match agent.get(&url).header("User-Agent", "Nightingale/1.0").call() {
                Ok(r) => r,
                Err(e) => {
                    warn!("[lrclib] Search request failed: {e}");
                    break;
                }
            };
            let values: Vec<serde_json::Value> = match resp.into_body().read_json() {
                Ok(r) => r,
                Err(e) => {
                    warn!("[lrclib] Failed to parse search results: {e}");
                    continue;
                }
            };
            for value in values {
                let Ok(mut candidate) = serde_json::from_value::<LrclibCandidate>(value) else {
                    continue;
                };
                candidate.provider = "lrclib".to_string();
                let Some(candidate) = parse_lyric_candidate(candidate) else {
                    continue;
                };
                push_unique_candidate(&mut live_lrclib, candidate);
            }
            if hints
                .best(&live_lrclib)
                .is_some_and(|r| hints.artist_matches(&r.artist_name))
            {
                break;
            }
        }
        if let Some(best) = hints.best(&live_lrclib) {
            cache_candidate_positive(&provider_cache, &lrclib_cache_key, best);
        }
        for cand in live_lrclib {
            push_unique_candidate(&mut results, cand);
        }
    }

    // 3. Optional unauthenticated NetEase Cloud Music provider.
    let netease_enabled = crate::config::AppConfig::load().netease_lyrics_enabled();
    let has_confident_lrclib = hints
        .best(&results)
        .is_some_and(|r| hints.artist_matches(&r.artist_name) && r.synced_lyrics.is_some());

    if netease_enabled && !has_confident_lrclib {
        if let Some(cached) = provider_cache.get(&netease_cache_key)
            && let Some(cand) = candidate_from_cached(cached)
        {
            info!("[lyrics] Positive cache hit for netease: {}", cand.track_name);
            push_unique_candidate(&mut results, cand);
        } else {
            let simp_title = to_simplified_chinese(primary_title);
            let simp_artist = to_simplified_chinese(primary_artist);
            match crate::lyrics_netease::search_and_fetch_best_netease(
                &simp_title,
                &simp_artist,
                song.duration_secs,
                hints.song_requests_cover(),
            ) {
                Ok(Some((hit, lyric))) => {
                    let synced = lyric.synced_lrc.or_else(|| {
                        lyric.yrc_lyrics.as_deref().and_then(|raw| {
                            crate::yrc::parse_yrc(raw)
                                .ok()
                                .map(|parsed| crate::yrc::yrc_to_lrc(&parsed))
                        })
                    });
                    let plain_lines: Vec<String> = synced
                        .as_deref()
                        .and_then(|lrc| lrc::parse_lrc(lrc).ok())
                        .map(|p| p.segments.into_iter().map(|s| s.text).collect())
                        .unwrap_or_default();
                    let cleaned_lines = lrc::clean_lrc_credits(plain_lines);
                    if !cleaned_lines.is_empty() || synced.is_some() {
                        let cand = LrclibCandidate {
                            provider: "netease".to_string(),
                            external_id: Some(hit.id.to_string()),
                            track_name: hit.track_name,
                            artist_name: hit.artist_name,
                            album_name: hit.album_name,
                            duration_secs: hit.duration_secs,
                            lines: cleaned_lines,
                            synced_lyrics: synced,
                            plain_lyrics: None,
                        };
                        cache_candidate_positive(&provider_cache, &netease_cache_key, &cand);
                        push_unique_candidate(&mut results, cand);
                    }
                }
                Ok(None) => {
                    info!("[netease] No matching lyrics found (not cached)");
                }
                Err(err) => {
                    warn!("[netease] Lookup failed ({err:?}); not cached");
                }
            }
        }
    }

    results.sort_by_key(|r| {
        let synced_bonus: i64 = if r.synced_lyrics.is_some() { 250 } else { 0 };
        std::cmp::Reverse(hints.score(r) + synced_bonus)
    });
    info!(
        "[lyrics] Combined search returned {} results with lyrics",
        results.len()
    );
    results
}

pub fn search_lrclib_for_hash(file_hash: &str) -> Vec<LrclibCandidate> {
    let Some(song) = library_db::load_song_by_hash(file_hash).ok().flatten() else {
        return Vec::new();
    };
    lrclib_candidates(&song)
}

pub fn load_lyrics_file(file_hash: &str) -> Option<LyricsFile> {
    let cache = CacheDir::new();
    let path = cache.lyrics_path(file_hash);
    if !path.is_file() {
        return None;
    }
    let bytes = std::fs::read(&path).ok()?;
    serde_json::from_slice::<LyricsFile>(&bytes).ok()
}

/// Read-only lookup of a sidecar LRC next to a local song's audio. Nothing is
/// written; the editor decides whether to save the text. Remote origins point
/// `Song.path` at a cache placeholder and USDX songs at their descriptor, so
/// both are skipped. Any failure is treated as "no sidecar".
pub fn load_sidecar_lrc(file_hash: &str) -> Option<SidecarLrc> {
    let song = library_db::load_song_by_hash(file_hash).ok().flatten()?;
    if !matches!(song.origin, SongOrigin::LocalFile) || song.usdx.is_some() {
        return None;
    }

    let parent = song.path.parent()?;
    let stem = song.path.file_stem()?.to_str()?;
    let (path, kind) = find_sidecar(parent, stem)?;

    // A symlinked sidecar must not read outside the song's own directory.
    let canonical_parent = parent.canonicalize().ok()?;
    let canonical_file = path.canonicalize().ok()?;
    if canonical_file.parent()? != canonical_parent.as_path() {
        return None;
    }

    let metadata = std::fs::metadata(&canonical_file).ok()?;
    if !metadata.is_file() || metadata.len() > SIDECAR_LRC_MAX_BYTES {
        return None;
    }

    let bytes = std::fs::read(&canonical_file).ok()?;
    let text = normalize_newlines(&decode_text(&bytes));
    if text.trim().is_empty() {
        return None;
    }

    Some(SidecarLrc {
        text,
        file_name: path.file_name()?.to_str()?.to_string(),
        kind,
    })
}

/// Windows LRC tools commonly write CRLF; the raw text lands in the editor and
/// is sent back on save, so stray returns are normalised here.
fn normalize_newlines(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn match_sidecar_name(name: &str, stem: &str) -> Option<(SidecarLrcKind, bool)> {
    let path = Path::new(name);
    let ext = path.extension()?.to_str()?;
    let kind = if ext.eq_ignore_ascii_case("lrc") {
        SidecarLrcKind::Lrc
    } else if ext.eq_ignore_ascii_case("elrc") {
        SidecarLrcKind::Elrc
    } else {
        return None;
    };
    let file_stem = path.file_stem()?.to_str()?;
    if !file_stem.eq_ignore_ascii_case(stem) {
        return None;
    }
    let exact = file_stem == stem && ext == kind.extension();
    Some((kind, exact))
}

/// Case-insensitive sibling lookup so `Song.LRC` still matches on
/// case-sensitive filesystems. Exact-case names win, then `.lrc` over `.elrc`,
/// then name order so `read_dir` ordering never changes the result.
fn find_sidecar(parent: &Path, stem: &str) -> Option<(PathBuf, SidecarLrcKind)> {
    let mut best: Option<((bool, u8, String), PathBuf, SidecarLrcKind)> = None;
    for entry in std::fs::read_dir(parent).ok()?.flatten() {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        let Some((kind, exact)) = match_sidecar_name(name, stem) else {
            continue;
        };
        // `metadata` follows symlinks; the caller's canonicalize check keeps
        // the target inside the song's directory.
        let path = entry.path();
        if !std::fs::metadata(&path).is_ok_and(|m| m.is_file()) {
            continue;
        }
        let key = (!exact, kind.rank(), name.to_string());
        if best.as_ref().is_none_or(|(current, _, _)| key < *current) {
            best = Some((key, path, kind));
        }
    }
    best.map(|(_, path, kind)| (path, kind))
}

pub fn save_lyrics_and_realign(file_hash: &str, lines: Vec<String>) -> Result<(), String> {
    if is_usdx_song(file_hash) {
        return Err("Cannot edit lyrics for USDX songs".to_string());
    }

    let normalized: Vec<String> = lines
        .into_iter()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();

    if normalized.is_empty() {
        return Err("Lyrics cannot be empty".to_string());
    }

    store_lyrics_and_realign(
        file_hash,
        &LyricsFile {
            lines: normalized,
            windows: None,
        },
    )
}

/// Save line-timed LRC and realign it: each line keeps its LRC timing as a
/// window and alignment only times the words inside it.
pub fn align_lrc_lyrics(file_hash: &str, lrc_text: &str) -> Result<(), String> {
    if is_usdx_song(file_hash) {
        return Err("Cannot edit lyrics for USDX songs".to_string());
    }

    let parsed = lrc::parse_lrc(lrc_text)?;
    let (lines, windows) = parsed
        .segments
        .iter()
        .map(|segment| {
            (
                segment.text.clone(),
                LineWindow {
                    start: segment.start,
                    end: segment.end,
                },
            )
        })
        .unzip();

    store_lyrics_and_realign(
        file_hash,
        &LyricsFile {
            lines,
            windows: Some(windows),
        },
    )
}

fn store_lyrics_and_realign(file_hash: &str, lyrics: &LyricsFile) -> Result<(), String> {
    let cache = CacheDir::new();
    let previous_language = library_db::load_song_by_hash(file_hash)
        .ok()
        .flatten()
        .and_then(|song| song.language);
    write_lyrics_json(&cache, file_hash, lyrics)
        .map_err(|e| format!("Failed to write lyrics file: {e}"))?;

    let _ = std::fs::remove_file(cache.transcript_path(file_hash));
    cache.delete_transcript_variants(file_hash);

    update_song_analyzed(file_hash, false, previous_language, None, None, None);
    enqueue_one(file_hash);
    Ok(())
}

/// Build the transcript JSON (playback shape) from parsed LRC segments.
fn build_lrc_transcript(
    parsed: &ParsedLrc,
    language: Option<&str>,
    key: Option<&str>,
    tempo: f64,
    no_stems: bool,
) -> serde_json::Value {
    serde_json::json!({
        // Leave language null when unknown so it isn't later mistaken for a
        // forced alignment language override (whisperx has no "unknown" model).
        "language": language,
        "source": "lrc",
        "key": key,
        "tempo": tempo,
        "no_stems": no_stems,
        "segments": parsed.segments,
    })
}

fn write_transcript_json(
    cache: &CacheDir,
    file_hash: &str,
    value: &serde_json::Value,
) -> std::io::Result<()> {
    let out = cache.transcript_path(file_hash);
    let json = serde_json::to_vec_pretty(value).map_err(std::io::Error::other)?;
    std::fs::write(&out, json)
}

/// Provide LRC / Enhanced LRC for a not-yet-analyzed song, building the
/// transcript directly and skipping transcription. When `separate_stems` is
/// true, a stems-only analysis pass is queued (guide vocals + karaoke
/// instrumental); otherwise the song plays over its original mix and the guide
/// control is hidden on playback.
pub fn provide_lrc(file_hash: &str, lrc_text: &str, separate_stems: bool) -> Result<(), String> {
    if is_usdx_song(file_hash) {
        return Err("Cannot provide lyrics for USDX songs".to_string());
    }

    let parsed = lrc::parse_lrc(lrc_text)?;

    let Some(song) = library_db::load_song_by_hash(file_hash).ok().flatten() else {
        return Err("Song not found".to_string());
    };

    let cache = CacheDir::new();
    cache.delete_transcript_variants(file_hash);
    let _ = std::fs::remove_file(cache.lyrics_path(file_hash));

    let language = song.language.clone();

    if separate_stems {
        let value = build_lrc_transcript(&parsed, language.as_deref(), None, 1.0, false);
        write_transcript_json(&cache, file_hash, &value)
            .map_err(|e| format!("Failed to write transcript: {e}"))?;
        // Stays not-analyzed until stem separation finishes.
        update_song_analyzed(file_hash, false, language, None, None, None);
        mark_stems_only(file_hash);
        enqueue_one(file_hash);
    } else {
        let value = build_lrc_transcript(&parsed, language.as_deref(), None, 1.0, true);
        write_transcript_json(&cache, file_hash, &value)
            .map_err(|e| format!("Failed to write transcript: {e}"))?;
        // Playing over the original mix needs no separation. Prepare everything
        // synchronously (materialize audio, detect the key) and only then mark
        // the song ready — no status-queue pass, and no transient window where
        // playback assets aren't in place yet.
        prepare_lrc_no_stems(file_hash).map_err(|e| e.to_string())?;
    }

    Ok(())
}

/// Apply provided timed LRC to an already-analyzed song, rebuilding the
/// transcript directly (no realignment) while keeping the existing stems.
pub fn apply_timed_lyrics(file_hash: &str, lrc_text: &str) -> Result<(), String> {
    if is_usdx_song(file_hash) {
        return Err("Cannot edit lyrics for USDX songs".to_string());
    }

    let parsed = lrc::parse_lrc(lrc_text)?;

    let Some(song) = library_db::load_song_by_hash(file_hash).ok().flatten() else {
        return Err("Song not found".to_string());
    };

    let cache = CacheDir::new();
    let meta = read_transcript_meta(&cache, file_hash);
    // Base (unshifted) key so timings line up with the canonical stems.
    let key = song.key.clone().or(meta.key);
    let no_stems = song.no_stems;

    // Timing changed: drop any tempo-shifted transcript variants and the plain
    // lyrics sidecar, and reset the song back to its base key/tempo.
    cache.delete_transcript_variants(file_hash);
    let _ = std::fs::remove_file(cache.lyrics_path(file_hash));

    let value = build_lrc_transcript(
        &parsed,
        song.language.as_deref(),
        key.as_deref(),
        1.0,
        no_stems,
    );
    write_transcript_json(&cache, file_hash, &value)
        .map_err(|e| format!("Failed to write transcript: {e}"))?;

    let mut updated = song;
    updated.is_analyzed = true;
    updated.transcript_source = Some(TranscriptSource::Lrc);
    updated.key = key;
    updated.override_key = None;
    updated.tempo = 1.0;
    updated.key_offset = 0;
    updated.no_stems = no_stems;
    library_db::update_song_fields(file_hash, &updated).map_err(|e| e.to_string())?;

    Ok(())
}

pub(crate) fn write_lyrics_file(
    cache: &CacheDir,
    file_hash: &str,
    lines: &[String],
) -> std::io::Result<PathBuf> {
    write_lyrics_json(
        cache,
        file_hash,
        &LyricsFile {
            lines: lines.to_vec(),
            windows: None,
        },
    )
}

fn write_lyrics_json(
    cache: &CacheDir,
    file_hash: &str,
    lyrics: &LyricsFile,
) -> std::io::Result<PathBuf> {
    let out = cache.lyrics_path(file_hash);
    let json = serde_json::to_vec_pretty(lyrics).map_err(std::io::Error::other)?;
    std::fs::write(&out, json)?;
    Ok(out)
}

/// Respect an existing lyric sidecar (including manual edits), then try
/// original-language human CC, LRCLIB, original-language automatic CC, ASR.
pub(crate) fn fetch_automatic_lyrics(song: &Song, cache: &CacheDir) -> Option<PathBuf> {
    let existing = cache.lyrics_path(&song.file_hash);
    if std::fs::read(&existing).ok()
        .and_then(|bytes| serde_json::from_slice::<LyricsFile>(&bytes).ok())
        .is_some_and(|lyrics| lyrics.lines.iter().any(|line| !line.trim().is_empty()))
    {
        return Some(existing);
    }
    let captions = crate::youtube_captions::YoutubeCaptions::probe(song);
    let from_cc = |automatic| {
        let lines = captions.as_ref()?.download(cache, automatic)?;
        // Realign the supplied words against separated vocals, rather than
        // assuming the video's line-level display timestamps are word timing.
        write_lyrics_file(cache, &song.file_hash, &lines).ok()
    };
    from_cc(false)
        .or_else(|| fetch_lrclib_lyrics(song, cache))
        .or_else(|| from_cc(true))
}

fn fetch_lrclib_lyrics(song: &Song, cache: &CacheDir) -> Option<PathBuf> {
    let candidates = lrclib_candidates(song);
    let hints = LrclibHints::from_song(song);
    let pick = hints.best(&candidates)?;
    // Use synced-only records as plain text when necessary. Line positions
    // are aligned to this video's actual audio, not copied from another MV.
    let lines: Vec<String> = if pick.lines.is_empty() {
        let parsed = pick.synced_lyrics.as_deref().and_then(|lrc| lrc::parse_lrc(lrc).ok())?;
        parsed.segments.into_iter().map(|segment| segment.text)
            .filter(|line| !line.trim().is_empty()).collect()
    } else {
        pick.lines.clone()
    };
    if lines.is_empty() { return None; }
    info!("[lrclib] Extracted {} lines from \"{}\" by \"{}\"", lines.len(), pick.track_name, pick.artist_name);
    match write_lyrics_file(cache, &song.file_hash, &lines) {
        Ok(out) => Some(out),
        Err(e) => {
            warn!("[lrclib] Failed to write lyrics: {e}");
            None
        }
    }
}

#[cfg(test)]
mod lrclib_search_tests {
    use super::*;
    use serde_json::json;

    fn candidate(title: &str, artist: &str, duration: f64) -> LrclibCandidate {
        parse_lyric_candidate(serde_json::from_value(json!({
            "trackName": title, "artistName": artist, "duration": duration,
            "albumName": "", "plainLyrics": "Test text", "syncedLyrics": null
        })).unwrap()).unwrap()
    }

    #[test]
    fn noisy_video_title_and_uploader_can_find_a_clean_track() {
        let hints = LrclibHints::new("高捷少女之歌-下一站與你-PV完整版", "Video Channel", "YouTube", 235.0, true);
        let good = candidate("下一站・與你", "KSP + 薛南", 235.0);
        let wrong = candidate("其他歌曲", "Video Channel", 235.0);
        assert_eq!(hints.title_similarity(&good.track_name), 100);
        assert!(hints.queries("高捷少女之歌-下一站與你-PV完整版", "Video Channel")
            .iter().any(|q| q == &format!("track_name={}", urlencoding::encode("下一站與你"))));
        // LRCLIB stores alternate releases with equivalent artist spellings.
        let results = vec![wrong, good,
            candidate("下一站．與你", "KSP   薛南", 235.0),
            candidate("下一站.與你", "KSP", 235.0)];
        assert!(hints.best(&results).is_some());
    }

    #[test]
    fn unknown_artist_still_searches_and_ambiguous_versions_do_not_auto_match() {
        let hints = LrclibHints::new("Example Song", "Unknown Artist", "", 180.0, true);
        assert!(!hints.queries("Example Song", "Unknown Artist").is_empty());
        assert!(hints.best(&[candidate("Example Song", "Singer 1", 180.0),
            candidate("Example Song", "Singer 2", 181.0)]).is_none());
        assert!(hints.best(&[candidate("Example Song", "Singer 1", 260.0)]).is_none());
        assert!(hints.best(&[candidate("Example Songs", "Singer 1", 180.0)]).is_none());
    }

    #[test]
    fn artist_and_duration_rank_the_correct_record() {
        let hints = LrclibHints::new("KSP - Example Song (Official MV)", "Upload Channel", "", 235.0, true);
        let results = vec![candidate("Example Song", "Another Artist", 235.0),
            candidate("Example Song", "KSP + Guest", 238.0)];
        assert_eq!(hints.best(&results).unwrap().artist_name, "KSP + Guest");
        let live = LrclibHints::new("Example Song - Live", "KSP", "", 235.0, true);
        assert!(live.best(&[candidate("Live", "Example Song", 235.0)]).is_none());
    }

    #[test]
    fn null_plain_lyrics_accepts_synced_only_and_skips_instrumental() {
        let synced = serde_json::from_value(json!({
            "trackName": "Example", "artistName": "Singer", "duration": 235,
            "plainLyrics": null, "syncedLyrics": "[00:01.00]Test text"
        })).unwrap();
        assert!(parse_lyric_candidate(synced).unwrap().synced_lyrics.is_some());
        let instrumental = serde_json::from_value(json!({
            "trackName": "Example", "plainLyrics": null, "syncedLyrics": null
        })).unwrap();
        assert!(parse_lyric_candidate(instrumental).is_none());
    }

    #[test]
    fn trad_to_simp_and_cover_filtering() {
        assert_eq!(to_simplified_chinese("周杰倫 愛你"), "周杰伦 爱你");
        let hints = LrclibHints::new("愛你", "王心凌", "", 210.0, false);
        let simp_cand = candidate("爱你", "王心凌", 210.0);
        assert!(hints.acceptable(&simp_cand));

        let cover_cand = candidate("爱你 (翻唱)", "某翻唱歌手", 210.0);
        assert!(!hints.acceptable(&cover_cand));

        let cover_en = candidate("Love Story (Acoustic Cover)", "Cover Band", 210.0);
        let orig_hints = LrclibHints::new("Love Story", "Taylor Swift", "", 210.0, false);
        assert!(!orig_hints.acceptable(&cover_en));
    }

    #[test]
    fn positive_cache_stores_hit_and_refuses_negative_cache() {
        let tmp = std::env::temp_dir().join(format!(
            "nightingale_lyrics_cache_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let cache = crate::lyrics_cache::PositiveLyricsCache::new(tmp.clone());
        let key = crate::lyrics_cache::cache_key_hash("lrclib", "test", "artist", Some(200.0));

        // Empty candidate must NOT be cached (no negative caching).
        let empty = LrclibCandidate {
            provider: "lrclib".to_string(),
            external_id: None,
            track_name: "Test".to_string(),
            artist_name: "Artist".to_string(),
            album_name: String::new(),
            duration_secs: 200.0,
            lines: Vec::new(),
            synced_lyrics: None,
            plain_lyrics: None,
        };
        cache_candidate_positive(&cache, &key, &empty);
        assert!(cache.get(&key).is_none());

        // Non-empty candidate IS cached and round-trips cleanly.
        let good = candidate("Test", "Artist", 200.0);
        cache_candidate_positive(&cache, &key, &good);
        let loaded = cache.get(&key).expect("positive hit should be cached");
        let restored = candidate_from_cached(loaded).expect("cached candidate should restore");
        assert_eq!(restored.track_name, "Test");
        assert_eq!(restored.lines, vec!["Test text"]);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
