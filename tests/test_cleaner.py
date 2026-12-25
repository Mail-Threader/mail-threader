from data_preparation.cleaner import clean_body, clean_qp_artifacts


def test_clean_body_empty():
	assert clean_body("") == ""
	assert clean_body(None) == ""


def test_clean_body_plain_text():
	result = clean_body("Hello world", is_html=False)
	assert "Hello world" in result


def test_clean_body_html_stripped():
	result = clean_body("<html><body><p>Hello</p></body></html>", is_html=True)
	assert "Hello" in result
	assert "<html>" not in result


def test_clean_body_html_auto_detected():
	result = clean_body("<div>Hello</div>")
	assert "Hello" in result


def test_clean_body_strips_quoting():
	result = clean_body("> quoted text\n> more\nactual reply")
	assert "actual reply" in result
	assert "quoted text" in result


def test_clean_body_removes_header_lines():
	result = clean_body("From: someone\nTo: someone\nSubject: re: stuff\nactual content")
	assert "actual content" in result


def test_clean_qp_artifacts_no_qp():
	assert clean_qp_artifacts("hello world") == "hello world"


def test_clean_qp_artifacts_with_qp():
	result = clean_qp_artifacts("=20hello=20world=20")
	assert "hello world" in result


def test_clean_body_empty_after_non_alpha():
	result = clean_body("1234 5678 90!@#$%^&*()")
	assert result == ""


def test_clean_body_keeps_original_case():
	assert clean_body("Meeting with Ken Lay in Houston") == "Meeting with Ken Lay in Houston"


def test_clean_body_keeps_line_breaks():
	assert clean_body("Hi  Jane,\n\n\n\nSee you \n at 5.") == "Hi Jane,\n\nSee you\nat 5."


def test_clean_body_keeps_text_between_star_lines():
	assert clean_body("Intro\n*******\nThe agenda\n*******\nBye") == "Intro\n\nThe agenda\n\nBye"


def test_clean_body_drops_legal_notices_between_star_lines():
	notice = "This email is intended solely for the use of the individual"
	assert clean_body(f"Hello\n*******\n{notice}\n*******") == "Hello"


def test_clean_qp_artifacts_leaves_links_alone():
	assert clean_qp_artifacts("http://x.com/?id=2001") == "http://x.com/?id=2001"
