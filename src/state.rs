use crate::detector::TextDetector;
use crate::recognizer::TextRecognizer;
use crate::renderer::Renderer;
use crate::translator::Translator;

pub struct AppState {
    pub detector: TextDetector,
    pub recognizer: Option<TextRecognizer>,
    pub translator: Option<Translator>,
    pub renderer: Option<Renderer>,
}
