from __future__ import annotations

from ptarmigan_flow import onboarding_strings

REQUIRED_KEYS = {
    "speech_cpp_title",
    "speech_cpp_checking",
    "speech_cpp_missing",
    "speech_cpp_old",
    "speech_cpp_available",
    "speech_cpp_downloading",
    "speech_cpp_verifying",
    "speech_cpp_installing",
    "speech_cpp_failed",
    "speech_cpp_unsupported",
    "speech_cpp_override_invalid",
    "speech_cpp_override_guidance",
    "speech_cpp_failure_guidance",
    "speech_cpp_start_failed",
    "speech_cpp_install",
    "speech_cpp_retry",
    "language_auto",
    "accessibility_body",
    "accessibility_title",
    "allow_button",
    "all_permissions_granted_started_message",
    "app_setup_title",
    "choose_language_body",
    "choose_language_title",
    "config_opened_message",
    "daemon_not_running_message",
    "daemon_start_failed_message",
    "dictation_running_menu",
    "dictation_stopped_message",
    "dictation_stopped_menu",
    "download_complete_message",
    "download_failed_message",
    "download_in_progress_message",
    "download_preparing_message",
    "dictionary_add_exact_button",
    "dictionary_add_regex_button",
    "dictionary_canonical_label",
    "dictionary_candidates_patterns_label",
    "dictionary_default_candidate",
    "dictionary_default_pattern",
    "dictionary_delete_button",
    "dictionary_duplicate_key_message",
    "dictionary_editor_title",
    "dictionary_exact_rules_description",
    "dictionary_exact_rules_title",
    "dictionary_invalid_rule_message",
    "dictionary_load_failed_message",
    "dictionary_new_exact_rule",
    "dictionary_new_regex_rule",
    "dictionary_no_rules",
    "dictionary_patterns_label",
    "dictionary_regex_rules_description",
    "dictionary_regex_rules_title",
    "dictionary_save_button",
    "dictionary_save_failed_message",
    "dictionary_saved_message",
    "dictionary_unsaved_changes_label",
    "done_body",
    "done_title",
    "edit_dictionary_menu",
    "grant_permissions_message",
    "hotkey_capture_change_button",
    "hotkey_capture_prompt",
    "hotkey_capture_unsupported",
    "hotkey_confirm_body",
    "hotkey_confirm_button",
    "hotkey_confirm_title",
    "hotkey_label_left_alt",
    "hotkey_label_left_cmd",
    "hotkey_label_left_ctrl",
    "hotkey_label_left_shift",
    "hotkey_label_right_alt",
    "hotkey_label_right_cmd",
    "hotkey_label_right_ctrl",
    "hotkey_label_right_shift",
    "hotkey_select_label",
    "input_monitoring_body",
    "input_monitoring_title",
    "language_chinese",
    "language_english",
    "language_japanese",
    "language_save_failed_message",
    "language_saved_message",
    "llm_ask_body",
    "llm_ask_skip_button",
    "llm_ask_title",
    "llm_ask_use_button",
    "llm_cli_privacy_note",
    "login_at_startup_button",
    "login_at_startup_menu",
    "login_disable_failed_message",
    "login_disabled_message",
    "login_enable_failed_message",
    "login_enabled_message",
    "microphone_body",
    "microphone_title",
    "model_unavailable_message",
    "selected_model_download_required_message",
    "open_config_advanced_button",
    "open_setup_menu",
    "open_system_settings_button",
    "output_clipboard_paste",
    "output_direct_typing",
    "memory_measuring_menu",
    "memory_unavailable_menu",
    "memory_value_menu",
    "memory_tooltip",
    "restart_menu",
    "quit_menu",
    "check_updates_menu",
    "update_available_menu",
    "update_checking_menu",
    "update_preparing_menu",
    "update_restart_menu",
    "update_up_to_date_title",
    "update_up_to_date_body",
    "update_available_title",
    "update_ready_title",
    "update_ready_body",
    "update_dev_build_title",
    "update_dev_build_body",
    "update_blocked_dev_build",
    "update_blocked_translocated",
    "update_blocked_not_writable",
    "update_blocked_no_asset",
    "update_check_failed_title",
    "update_failed_title",
    "update_failed_body",
    "update_restart_button",
    "update_release_notes_button",
    "update_later_button",
    "update_ok_button",
    "restart_app_button",
    "restart_failed_message",
    "restart_failed_guidance",
    "restart_required_note",
    "route_dictionary",
    "route_glossary",
    "glossary_save_button",
    "glossary_saved_message",
    "glossary_save_failed_message",
    "route_onboarding",
    "route_settings",
    "save_error_unknown",
    "save_in_progress",
    "save_refresh_failed_message",
    "save_retry_button",
    "save_retry_hint",
    "settings_button",
    "settings_hotkey_help",
    "settings_hotkey_label",
    "settings_language_help",
    "settings_language_label",
    "settings_transcript_mode_label",
    "settings_transcript_mode_intended",
    "settings_transcript_mode_verbatim",
    "settings_transcript_mode_help",
    "settings_llm_base_url_label",
    "settings_llm_cli_model_help",
    "settings_llm_cli_model_label",
    "settings_llm_cli_timeout_help",
    "settings_llm_cli_timeout_label",
    "settings_llm_readable_format_disabled",
    "settings_llm_readable_format_help",
    "settings_llm_readable_format_label",
    "settings_llm_readable_format_off",
    "settings_llm_readable_format_email",
    "settings_llm_readable_format_chat",
    "settings_llm_glossary_label",
    "settings_llm_glossary_help",
    "settings_llm_mode_always",
    "settings_llm_mode_ask",
    "settings_llm_mode_label",
    "settings_llm_mode_never",
    "settings_llm_model_label",
    "settings_llm_opencode_model_error",
    "settings_llm_opencode_model_help",
    "settings_llm_provider_label",
    "settings_llm_provider_help",
    "settings_llm_section_title",
    "settings_load_failed_message",
    "settings_menu",
    "settings_model_download_button",
    "settings_model_download_done_message",
    "settings_model_busy_message",
    "settings_model_refresh_failed_message",
    "settings_model_download_error_message",
    "settings_model_downloaded_badge",
    "settings_model_label",
    "settings_model_preparing_message",
    "settings_model_retry_button",
    "settings_tinyasr_unsupported_message",
    "settings_tinyasr_other_language_note",
    "settings_models_section_title",
    "settings_no_models_message",
    "settings_open_config_button",
    "settings_output_mode_help",
    "settings_output_mode_label",
    "settings_recording_start_sound_label",
    "settings_recording_start_sound_volume_label",
    "settings_recording_start_sound_off",
    "settings_recording_start_sound_on",
    "settings_save_button",
    "settings_save_failed_message",
    "settings_saved_message",
    "settings_validation_error",
    "settings_window_title",
    "setup_item_accessibility",
    "setup_item_hotkey",
    "setup_item_input_monitoring",
    "setup_item_language",
    "setup_item_microphone",
    "setup_item_separator",
    "setup_required_menu",
    "start_dictation_button",
    "status_granted",
    "status_waiting",
    "stop_dictation_button",
    "voice_input_started_message",
    "webui_error_title",
}


def test_supported_languages_have_identical_required_key_sets() -> None:
    key_sets = {
        language: set(onboarding_strings.strings_for(language)) for language in ("en", "ja", "zh")
    }

    assert key_sets["en"] == REQUIRED_KEYS
    assert key_sets["ja"] == REQUIRED_KEYS
    assert key_sets["zh"] == REQUIRED_KEYS


def test_strings_for_unknown_language_falls_back_to_english() -> None:
    assert onboarding_strings.strings_for("de") == onboarding_strings.strings_for("en")


def test_strings_for_missing_key_falls_back_to_english(monkeypatch) -> None:
    localized = {
        language: dict(onboarding_strings.ONBOARDING_STRINGS[language])
        for language in ("en", "ja", "zh")
    }
    del localized["ja"]["restart_required_note"]
    monkeypatch.setattr(onboarding_strings, "ONBOARDING_STRINGS", localized)

    strings = onboarding_strings.strings_for("ja")

    assert strings["restart_required_note"] == localized["en"]["restart_required_note"]
    assert strings["app_setup_title"] == "PtarmiganFlow セットアップ"


def test_settings_open_config_button_translations_are_exact() -> None:
    assert onboarding_strings.strings_for("en")["settings_open_config_button"] == (
        "Open config file"
    )
    assert onboarding_strings.strings_for("ja")["settings_open_config_button"] == (
        "設定ファイルを開く"
    )
    assert onboarding_strings.strings_for("zh")["settings_open_config_button"] == ("打开配置文件")


def test_glossary_labels_and_help_explain_preferred_spellings_with_llm_correction() -> None:
    expected = {
        "en": (
            "Frequently used terms",
            "Enter one term per line, using your preferred spelling. "
            "These terms guide LLM correction when it is enabled; "
            "they are not a replacement dictionary.",
        ),
        "ja": (
            "よく使う言葉",
            "使いたい表記で1行に1つ入力してください。LLM補正を使うときに表記の参考にします。"
            "文字を置き換える変換辞書ではありません。",
        ),
        "zh": (
            "常用词语",
            "每行输入一个词语，使用您希望的写法。启用LLM修正时会参考这些写法。"
            "这不是用于替换文字的转换词典。",
        ),
    }
    for language, (label, help_text) in expected.items():
        strings = onboarding_strings.strings_for(language)
        assert strings["settings_llm_glossary_label"] == label
        assert strings["settings_llm_glossary_help"] == help_text


def test_readable_format_style_labels_are_exact() -> None:
    expected = {
        "en": ("Off", "Email style (paragraphs)", "Chat style (more line breaks)"),
        "ja": ("オフ", "メール向け（段落を空行で区切る）", "チャット向け（1文ごとに改行）"),
        "zh": ("关闭", "邮件风格（分段）", "聊天风格（逐句换行）"),
    }
    for language, labels in expected.items():
        strings = onboarding_strings.strings_for(language)
        assert (
            strings["settings_llm_readable_format_off"],
            strings["settings_llm_readable_format_email"],
            strings["settings_llm_readable_format_chat"],
        ) == labels
        assert "settings_llm_readable_format_on" not in strings


def test_required_japanese_translations_are_exact() -> None:
    strings = onboarding_strings.strings_for("ja")

    assert strings["start_dictation_button"] == "音声入力を開始"
    assert strings["stop_dictation_button"] == "音声入力を停止"
    assert strings["dictation_running_menu"] == "音声入力 実行中"
    assert strings["dictation_stopped_menu"] == "音声入力 停止中"
    assert strings["settings_menu"] == "設定"
    assert strings["edit_dictionary_menu"] == "変換辞書を編集"
    assert strings["quit_menu"] == "終了"
    assert strings["grant_permissions_message"] == (
        "音声入力を開始する前にすべての権限を許可してください。"
    )
    assert strings["hotkey_confirm_title"] == "使用するホットキーを確認"
    assert strings["hotkey_confirm_body"] == (
        "音声入力中に押し続けるキーを選択します。あとで設定から変更できます。"
    )
    assert strings["hotkey_select_label"] == "使用するキー"
    assert strings["hotkey_confirm_button"] == "このキーを使う"
    assert strings["daemon_not_running_message"] == "音声入力デーモンはまだ起動していません。"
    assert strings["daemon_start_failed_message"] == "音声入力を開始できませんでした: {error}"
    assert strings["download_preparing_message"] == "モデルを準備中..."
    assert strings["download_in_progress_message"] == "モデルをダウンロード中... {percent}"
    assert strings["download_complete_message"] == "ダウンロードが完了しました。"
    assert strings["download_failed_message"] == ("モデルのダウンロードに失敗しました: {error}")
    assert strings["voice_input_started_message"] == "音声入力を開始しました。"
    assert strings["all_permissions_granted_started_message"] == (
        "すべての権限が許可されました。音声入力を開始しました。"
    )
    assert strings["dictation_stopped_message"] == "音声入力を停止しました。"
    assert strings["restart_failed_message"] == "アプリを再起動できませんでした。"
    assert strings["language_saved_message"] == "{path} に言語設定を保存しました。"
    assert strings["language_save_failed_message"] == "言語設定を保存できませんでした: {error}"
    assert strings["config_opened_message"] == "設定ファイルを開きました: {path}"
    assert strings["login_at_startup_menu"] == "ログイン時に起動"
    assert strings["login_enabled_message"] == "ログイン時に起動する設定を有効にしました。"
    assert strings["login_disabled_message"] == "ログイン時に起動する設定を無効にしました。"
    assert strings["login_enable_failed_message"] == (
        "ログイン時に起動する設定を有効にできませんでした。"
    )
    assert strings["login_disable_failed_message"] == (
        "ログイン時に起動する設定を無効にできませんでした。"
    )
    assert strings["dictionary_editor_title"] == "変換辞書"
    assert strings["dictionary_exact_rules_title"] == "完全一致ルール"
    assert strings["dictionary_regex_rules_title"] == "正規表現ルール"
    assert strings["dictionary_canonical_label"] == "正規表記"
    assert strings["dictionary_candidates_patterns_label"] == (
        "候補の表記（カンマまたは改行区切り）"
    )
    assert strings["dictionary_patterns_label"] == "パターン（カンマまたは改行区切り）"
    assert strings["dictionary_no_rules"] == "ルールがありません"
    assert strings["dictionary_add_exact_button"] == "完全一致を追加"
    assert strings["dictionary_add_regex_button"] == "正規表現を追加"
    assert strings["dictionary_save_button"] == "保存"
    assert strings["dictionary_delete_button"] == "削除"
    assert strings["dictionary_saved_message"] == (
        "保存しました。反映には音声入力を再起動してください。"
    )
    assert strings["dictionary_load_failed_message"] == "変換辞書を読み込めませんでした: {error}"
    assert strings["dictionary_save_failed_message"] == "変換辞書を保存できませんでした: {error}"
    assert strings["dictionary_invalid_rule_message"] == (
        "無効な辞書ルール: [{section}] {key} {pattern}: {message}"
    )
    assert strings["model_unavailable_message"] == (
        "このアプリ版では設定中のモデル {model} は利用できません。"
        "設定からモデルを選択してください。"
    )
    assert strings["route_onboarding"] == "セットアップ"
    assert strings["route_settings"] == "設定"
    assert strings["route_dictionary"] == "辞書"
    assert strings["route_glossary"] == "よく使う言葉"
    assert strings["glossary_saved_message"] == (
        "よく使う言葉を保存しました。反映には音声入力を再起動してください。"
    )
    assert strings["status_waiting"] == "待機中"
    assert strings["status_granted"] == "許可済み"
    assert strings["settings_models_section_title"] == "モデル"
    assert strings["settings_model_download_button"] == "ダウンロード"
    assert strings["settings_model_downloaded_badge"] == "DL済み"
    assert strings["settings_llm_section_title"] == "LLM補正"
    assert strings["settings_llm_mode_label"] == "モード"
    assert strings["settings_llm_mode_always"] == "常に使う"
    assert strings["settings_llm_mode_never"] == "使わない"
    assert strings["settings_llm_mode_ask"] == "毎回確認"
    assert strings["settings_llm_provider_label"] == "プロバイダー"
    assert strings["settings_llm_model_label"] == "モデル"
    assert strings["settings_llm_base_url_label"] == "Base URL"
    assert strings["webui_error_title"] == "エラー"


def test_chinese_translations_are_simplified_and_complete() -> None:
    strings = onboarding_strings.strings_for("zh")

    assert strings["start_dictation_button"] == "开始语音输入"
    assert strings["stop_dictation_button"] == "停止语音输入"
    assert strings["dictation_running_menu"] == "语音输入 运行中"
    assert strings["dictation_stopped_menu"] == "语音输入 已停止"
    assert strings["settings_menu"] == "设置"
    assert strings["edit_dictionary_menu"] == "编辑转换词典"
    assert strings["dictionary_editor_title"] == "转换词典"
    assert strings["dictionary_saved_message"] == "已保存。请重启语音输入以应用更改。"
    assert strings["download_preparing_message"] == "正在准备模型..."
    assert strings["download_in_progress_message"] == "正在下载模型... {percent}"
    assert strings["download_complete_message"] == "下载完成。"
    assert strings["download_failed_message"] == "模型下载失败: {error}"
    assert strings["model_unavailable_message"] == (
        "此应用版本无法使用当前设置的模型 {model}。请在设置中选择模型。"
    )
    assert strings["route_onboarding"] == "设置"
    assert strings["route_settings"] == "设置"
    assert strings["route_dictionary"] == "转换词典"
    assert strings["route_glossary"] == "常用词语"
    assert strings["glossary_saved_message"] == "常用词语已保存。请重启语音输入以应用更改。"
    assert strings["status_waiting"] == "等待中"
    assert strings["status_granted"] == "已允许"
    assert strings["hotkey_confirm_title"] == "确认要使用的热键"
    assert strings["hotkey_confirm_body"] == "选择语音输入时需要按住的键。之后可在设置中更改。"
    assert strings["hotkey_select_label"] == "使用的键"
    assert strings["hotkey_confirm_button"] == "使用此键"
    assert strings["settings_llm_section_title"] == "LLM 修正"
