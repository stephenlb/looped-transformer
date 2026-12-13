/// Looped Transformer
/// Looped Transformer
/// Looped Transformer
/// Based on: https://yifanzhang-pro.github.io/recurrent-looped-tranformer/Recurrent_Looped_Transformer.pdf


//Weights Bias <-> Parameters


///  Outline of 
///  "Hi stephen whats kernal" --> Tokens
///   0  1       2     3
///  embedding layer
///  0 [1,2,3,4,5]   Hi
///  1 [1,2,3,4,5] stephen
///  2 [1,2,3,4,5] whats
///  3 [1,2,3,4,5] kernal
///  positional encoding (rotary encoding)
///  Decoder/Encoder <----------------  
    ///  input layer                 |
    ///  Self Attention -> QKV O     | 3x
    ///  Output ----------------------
   //tokesn -> Q -> Matrix 2d Array
   // K -> Matrix 2d Array
   // V -> Matrix 2d Array
/// Output -> logits "next most likely word"
/// Softmax
/// Select token
/// "do"
/// 
/// 
/// 

struct Attention {
}

// Loopped
struct DecoderBlock {
    attention: Attention
}

struct FeedForward {
    linear1: String,
    activation: String,
    linear2: String,
}

struct RecurrentLoopedTransfomer {
    embedding: String
}

fn main() {
    println!("Hello, world!");
}
