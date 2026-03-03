use anyhow::{bail, Context, Result};
use reqwest::multipart::{Form, Part};

use crate::config::TranscriptionConfig;

/// Maximum upload size accepted by the Groq Whisper API (25 MB).
const MAX_AUDIO_BYTES: usize = 25 * 1024 * 1024;
const KIE_DEFAULT_CREATE_TASK_URL: &str = "https://api.kie.ai/api/v1/jobs/createTask";
const KIE_DEFAULT_QUERY_TASK_URL: &str = "https://api.kie.ai/api/v1/jobs/recordInfo";

/// Map file extension to MIME type for Whisper-compatible transcription APIs.
fn mime_for_audio(extension: &str) -> Option<&'static str> {
    match extension.to_ascii_lowercase().as_str() {
        "flac" => Some("audio/flac"),
        "mp3" | "mpeg" | "mpga" => Some("audio/mpeg"),
        "mp4" | "m4a" => Some("audio/mp4"),
        "ogg" | "oga" => Some("audio/ogg"),
        "opus" => Some("audio/opus"),
        "wav" => Some("audio/wav"),
        "webm" => Some("audio/webm"),
        _ => None,
    }
}

/// Normalize audio filename for Whisper-compatible APIs.
///
/// Groq validates the filename extension — `.oga` (Opus-in-Ogg) is not in
/// its accepted list, so we rewrite it to `.ogg`.
fn normalize_audio_filename(file_name: &str) -> String {
    match file_name.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case("oga") => format!("{stem}.ogg"),
        _ => file_name.to_string(),
    }
}

fn is_kie_speech_to_text_config(config: &TranscriptionConfig) -> bool {
    config
        .model
        .trim()
        .eq_ignore_ascii_case("elevenlabs/speech-to-text")
        || config.api_url.contains("api.kie.ai")
}

fn derive_kie_urls(config: &TranscriptionConfig) -> (String, String) {
    let api_url = config.api_url.trim();
    if api_url.is_empty() {
        return (
            KIE_DEFAULT_CREATE_TASK_URL.to_string(),
            KIE_DEFAULT_QUERY_TASK_URL.to_string(),
        );
    }

    if api_url.contains("createTask") {
        return (
            api_url.to_string(),
            api_url.replace("createTask", "recordInfo"),
        );
    }

    if api_url.contains("recordInfo") {
        return (
            api_url.replace("recordInfo", "createTask"),
            api_url.to_string(),
        );
    }

    if api_url.contains("api.kie.ai") {
        return (
            KIE_DEFAULT_CREATE_TASK_URL.to_string(),
            KIE_DEFAULT_QUERY_TASK_URL.to_string(),
        );
    }

    (
        KIE_DEFAULT_CREATE_TASK_URL.to_string(),
        KIE_DEFAULT_QUERY_TASK_URL.to_string(),
    )
}

fn parse_env_bool(name: &str, default: bool) -> Result<bool> {
    let value = match std::env::var(name) {
        Ok(v) => v,
        Err(_) => return Ok(default),
    };
    let normalized = value.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => bail!("{name} must be true/false"),
    }
}

fn extract_kie_transcript(result_json: &str) -> Option<String> {
    let parsed: serde_json::Value = serde_json::from_str(result_json).ok()?;
    let obj = parsed.get("resultObject").unwrap_or(&parsed);

    for key in ["text", "transcript", "content"] {
        if let Some(value) = obj.get(key).and_then(serde_json::Value::as_str) {
            let text = value.trim();
            if !text.is_empty() {
                return Some(text.to_string());
            }
        }
    }

    if let Some(words) = obj.get("words").and_then(serde_json::Value::as_array) {
        let mut combined = String::new();
        for item in words {
            if let Some(text) = item.get("text").and_then(serde_json::Value::as_str) {
                combined.push_str(text);
            }
        }
        let combined = combined.trim();
        if !combined.is_empty() {
            return Some(combined.to_string());
        }
    }

    None
}

async fn transcribe_via_kie(audio_url: &str, config: &TranscriptionConfig) -> Result<String> {
    let api_key = std::env::var("KIE_API_KEY")
        .context("KIE_API_KEY environment variable is not set — required for Kie speech-to-text")?;

    let (create_task_url, query_task_url) = derive_kie_urls(config);
    let tag_audio_events = parse_env_bool("KIE_STT_TAG_AUDIO_EVENTS", true)?;
    let diarize = parse_env_bool("KIE_STT_DIARIZE", true)?;

    let language_code = std::env::var("KIE_STT_LANGUAGE_CODE")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .or_else(|| config.language.clone())
        .unwrap_or_default();

    let model = if config.model.trim().is_empty() {
        "elevenlabs/speech-to-text".to_string()
    } else {
        config.model.trim().to_string()
    };

    let create_payload = serde_json::json!({
        "model": model,
        "input": {
            "audio_url": audio_url,
            "language_code": language_code,
            "tag_audio_events": tag_audio_events,
            "diarize": diarize
        }
    });

    let client = crate::config::build_runtime_proxy_client("transcription.kie");
    let create_resp = client
        .post(&create_task_url)
        .bearer_auth(&api_key)
        .json(&create_payload)
        .send()
        .await
        .context("Failed to create Kie transcription task")?;

    let create_status = create_resp.status();
    let create_body: serde_json::Value = create_resp
        .json()
        .await
        .context("Failed to parse Kie createTask response")?;

    if !create_status.is_success() {
        let msg = create_body
            .get("msg")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown error");
        bail!("Kie createTask failed ({}): {}", create_status, msg);
    }

    let code = create_body
        .get("code")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or_default();
    if code != 200 {
        let msg = create_body
            .get("msg")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown error");
        bail!("Kie createTask error (code={}): {}", code, msg);
    }

    let task_id = create_body
        .get("data")
        .and_then(|data| data.get("taskId"))
        .and_then(serde_json::Value::as_str)
        .context("Kie createTask response missing data.taskId")?
        .to_string();

    let poll_interval = std::env::var("KIE_POLL_INTERVAL")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| *v >= 0.2 && *v <= 60.0)
        .unwrap_or(2.0);
    let timeout_secs = std::env::var("KIE_TIMEOUT_SEC")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|v| *v >= 5)
        .unwrap_or(120);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(timeout_secs);

    loop {
        if std::time::Instant::now() >= deadline {
            bail!(
                "Timed out waiting for Kie transcription after {} seconds",
                timeout_secs
            );
        }

        let query_resp = client
            .get(&query_task_url)
            .bearer_auth(&api_key)
            .query(&[("taskId", task_id.as_str())])
            .send()
            .await
            .context("Failed to query Kie transcription task")?;

        let query_status = query_resp.status();
        let query_body: serde_json::Value = query_resp
            .json()
            .await
            .context("Failed to parse Kie recordInfo response")?;

        if !query_status.is_success() {
            let msg = query_body
                .get("msg")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown error");
            bail!("Kie recordInfo failed ({}): {}", query_status, msg);
        }

        let query_code = query_body
            .get("code")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or_default();
        if query_code != 200 {
            let msg = query_body
                .get("msg")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown error");
            bail!("Kie recordInfo error (code={}): {}", query_code, msg);
        }

        let data = query_body
            .get("data")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let state = data
            .get("state")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();

        match state.as_str() {
            "success" => {
                let result_json = data
                    .get("resultJson")
                    .and_then(serde_json::Value::as_str)
                    .context("Kie success response missing data.resultJson")?;
                let transcript = extract_kie_transcript(result_json)
                    .context("Kie transcription result did not include transcript text")?;
                if transcript.trim().is_empty() {
                    bail!("Kie transcription returned empty text");
                }
                return Ok(transcript);
            }
            "fail" => {
                let fail_code = data.get("failCode").and_then(serde_json::Value::as_i64);
                let fail_msg = data
                    .get("failMsg")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("unknown error");
                bail!(
                    "Kie transcription failed (failCode={:?}): {}",
                    fail_code,
                    fail_msg
                );
            }
            _ => {
                tokio::time::sleep(std::time::Duration::from_secs_f64(poll_interval)).await;
            }
        }
    }
}

pub fn uses_kie_speech_to_text(config: &TranscriptionConfig) -> bool {
    is_kie_speech_to_text_config(config)
}

/// Transcribe audio bytes via a Whisper-compatible transcription API.
///
/// Returns the transcribed text on success.  Requires `GROQ_API_KEY` in the
/// environment.  The caller is responsible for enforcing duration limits
/// *before* downloading the file; this function enforces the byte-size cap.
pub async fn transcribe_audio(
    audio_data: Vec<u8>,
    file_name: &str,
    config: &TranscriptionConfig,
) -> Result<String> {
    if audio_data.len() > MAX_AUDIO_BYTES {
        bail!(
            "Audio file too large ({} bytes, max {MAX_AUDIO_BYTES})",
            audio_data.len()
        );
    }

    let normalized_name = normalize_audio_filename(file_name);
    let extension = normalized_name
        .rsplit_once('.')
        .map(|(_, e)| e)
        .unwrap_or("");
    let mime = mime_for_audio(extension).ok_or_else(|| {
        anyhow::anyhow!(
            "Unsupported audio format '.{extension}' — accepted: flac, mp3, mp4, mpeg, mpga, m4a, ogg, opus, wav, webm"
        )
    })?;

    let api_key = std::env::var("GROQ_API_KEY").context(
        "GROQ_API_KEY environment variable is not set — required for voice transcription",
    )?;

    let client = crate::config::build_runtime_proxy_client("transcription.groq");

    let file_part = Part::bytes(audio_data)
        .file_name(normalized_name)
        .mime_str(mime)?;

    let mut form = Form::new()
        .part("file", file_part)
        .text("model", config.model.clone())
        .text("response_format", "json");

    if let Some(ref lang) = config.language {
        form = form.text("language", lang.clone());
    }

    let resp = client
        .post(&config.api_url)
        .bearer_auth(&api_key)
        .multipart(form)
        .send()
        .await
        .context("Failed to send transcription request")?;

    let status = resp.status();
    let body: serde_json::Value = resp
        .json()
        .await
        .context("Failed to parse transcription response")?;

    if !status.is_success() {
        let error_msg = body["error"]["message"].as_str().unwrap_or("unknown error");
        bail!("Transcription API error ({}): {}", status, error_msg);
    }

    let text = body["text"]
        .as_str()
        .context("Transcription response missing 'text' field")?
        .to_string();

    Ok(text)
}

pub async fn transcribe_audio_from_url(audio_url: &str, config: &TranscriptionConfig) -> Result<String> {
    if !is_kie_speech_to_text_config(config) {
        bail!(
            "URL-based transcription is only supported for Kie speech-to-text backend"
        );
    }
    transcribe_via_kie(audio_url, config).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn rejects_oversized_audio() {
        let big = vec![0u8; MAX_AUDIO_BYTES + 1];
        let config = TranscriptionConfig::default();

        let err = transcribe_audio(big, "test.ogg", &config)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("too large"),
            "expected size error, got: {err}"
        );
    }

    #[tokio::test]
    async fn rejects_missing_api_key() {
        // Ensure the key is absent for this test
        std::env::remove_var("GROQ_API_KEY");

        let data = vec![0u8; 100];
        let config = TranscriptionConfig::default();

        let err = transcribe_audio(data, "test.ogg", &config)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("GROQ_API_KEY"),
            "expected missing-key error, got: {err}"
        );
    }

    #[test]
    fn mime_for_audio_maps_accepted_formats() {
        let cases = [
            ("flac", "audio/flac"),
            ("mp3", "audio/mpeg"),
            ("mpeg", "audio/mpeg"),
            ("mpga", "audio/mpeg"),
            ("mp4", "audio/mp4"),
            ("m4a", "audio/mp4"),
            ("ogg", "audio/ogg"),
            ("oga", "audio/ogg"),
            ("opus", "audio/opus"),
            ("wav", "audio/wav"),
            ("webm", "audio/webm"),
        ];
        for (ext, expected) in cases {
            assert_eq!(
                mime_for_audio(ext),
                Some(expected),
                "failed for extension: {ext}"
            );
        }
    }

    #[test]
    fn mime_for_audio_case_insensitive() {
        assert_eq!(mime_for_audio("OGG"), Some("audio/ogg"));
        assert_eq!(mime_for_audio("MP3"), Some("audio/mpeg"));
        assert_eq!(mime_for_audio("Opus"), Some("audio/opus"));
    }

    #[test]
    fn mime_for_audio_rejects_unknown() {
        assert_eq!(mime_for_audio("txt"), None);
        assert_eq!(mime_for_audio("pdf"), None);
        assert_eq!(mime_for_audio("aac"), None);
        assert_eq!(mime_for_audio(""), None);
    }

    #[test]
    fn normalize_audio_filename_rewrites_oga() {
        assert_eq!(normalize_audio_filename("voice.oga"), "voice.ogg");
        assert_eq!(normalize_audio_filename("file.OGA"), "file.ogg");
    }

    #[test]
    fn normalize_audio_filename_preserves_accepted() {
        assert_eq!(normalize_audio_filename("voice.ogg"), "voice.ogg");
        assert_eq!(normalize_audio_filename("track.mp3"), "track.mp3");
        assert_eq!(normalize_audio_filename("clip.opus"), "clip.opus");
    }

    #[test]
    fn normalize_audio_filename_no_extension() {
        assert_eq!(normalize_audio_filename("voice"), "voice");
    }

    #[tokio::test]
    async fn rejects_unsupported_audio_format() {
        let data = vec![0u8; 100];
        let config = TranscriptionConfig::default();

        let err = transcribe_audio(data, "recording.aac", &config)
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Unsupported audio format"),
            "expected unsupported-format error, got: {msg}"
        );
        assert!(
            msg.contains(".aac"),
            "error should mention the rejected extension, got: {msg}"
        );
    }
}
