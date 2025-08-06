use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AstNode {
    Function {
        name: String,
        params: Vec<String>,
        body: Vec<AstNode>,
    },
    Struct {
        name: String,
        fields: Vec<AstField>,
    },
    Enum {
        name: String,
        variants: Vec<AstVariant>,
    },
    Variable {
        name: String,
        type_: String,
        value: Option<Box<AstNode>>,
    },
    Assignment {
        var: String,
        value: Box<AstNode>,
    },
    Loop {
        iter: String,
        body: Vec<AstNode>,
    },
    Condition {
        condition: Box<AstNode>,
        then_branch: Vec<AstNode>,
        else_branch: Option<Vec<AstNode>>,
    },
    BinaryOp {
        op: String,
        left: Box<AstNode>,
        right: Box<AstNode>,
    },
    Literal {
        value: String, // ou i32/f32 selon les besoins
    },
    Call {
        name: String,
        args: Vec<AstNode>,
    },
    // ... tu peux rajouter des cas spécifiques
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AstField {
    pub name: String,
    pub type_: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AstVariant {
    pub name: String,
    pub fields: Vec<AstField>,
}
