//! The issue's tool schemas for a parameter declared as a union, and the
//! calls that carry them.
//!
//! Port of `zig/src/server/tool_union_witness.zig` (221 lines).

use serde_json::Value;

/// The shell tool's request parameter as the issue declares it: one object.
///
/// Upstream: `object_schema` (tool_union_witness.zig:8).
pub const OBJECT_SCHEMA: &str = "{\"type\":\"object\",\"properties\":{\"action\":{\"type\":\"string\",\"enum\":[\"run\"]},\"command\":{\"type\":\"string\"}},\"required\":[\"action\",\"command\"]}";

/// The issue's second schema: a oneOf of two objects.
///
/// Upstream: `one_of_schema` (tool_union_witness.zig:11).
pub const ONE_OF_SCHEMA: &str = "{\"oneOf\":[{\"type\":\"object\",\"properties\":{\"action\":{\"type\":\"string\",\"enum\":[\"run\"]},\"command\":{\"type\":\"string\"}},\"required\":[\"action\",\"command\"]},{\"type\":\"object\",\"properties\":{\"action\":{\"type\":\"string\",\"enum\":[\"poll\"]},\"handle\":{\"type\":\"string\"}},\"required\":[\"action\",\"handle\"]}]}";

/// The issue's two objects under anyOf.
///
/// Upstream: `any_of_schema` (tool_union_witness.zig:14).
pub const ANY_OF_SCHEMA: &str = "{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"action\":{\"type\":\"string\",\"enum\":[\"run\"]},\"command\":{\"type\":\"string\"}},\"required\":[\"action\",\"command\"]},{\"type\":\"object\",\"properties\":{\"action\":{\"type\":\"string\",\"enum\":[\"poll\"]},\"handle\":{\"type\":\"string\"}},\"required\":[\"action\",\"handle\"]}]}";

/// A union of a string and an object.
///
/// Upstream: `string_or_object_schema` (tool_union_witness.zig:17).
pub const STRING_OR_OBJECT_SCHEMA: &str = "{\"oneOf\":[{\"type\":\"string\"},{\"type\":\"object\",\"properties\":{\"action\":{\"type\":\"string\"}}}]}";

/// A list of types, the other spelling of a union.
///
/// Upstream: `type_list_schema` (tool_union_witness.zig:20).
pub const TYPE_LIST_SCHEMA: &str = "{\"type\":[\"object\",\"null\"]}";

/// A union whose branch is itself a union.
///
/// Upstream: `nested_schema` (tool_union_witness.zig:23).
pub const NESTED_SCHEMA: &str = "{\"oneOf\":[{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"action\":{\"type\":\"string\"}}}]},{\"type\":\"object\",\"properties\":{\"handle\":{\"type\":\"string\"}}}]}";

/// A plain string parameter.
///
/// Upstream: `string_schema` (tool_union_witness.zig:26).
pub const STRING_SCHEMA: &str = "{\"type\":\"string\"}";

/// A union whose branches are all strings.
///
/// Upstream: `string_union_schema` (tool_union_witness.zig:29).
pub const STRING_UNION_SCHEMA: &str = "{\"oneOf\":[{\"type\":\"string\"},{\"type\":\"string\"}]}";

/// One schema, one value the model wrote, and the arguments the client must see.
///
/// Upstream: `Case` (tool_union_witness.zig:32).
#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub schema: &'static str,
    /// The members of the parameters root the schema's references point into.
    pub defs: &'static str,
    pub value: &'static str,
    pub expected: &'static str,
}

/// Upstream: `cases` (tool_union_witness.zig:40).
pub const CASES: [Case; 11] = [
    Case { schema: OBJECT_SCHEMA, defs: "", value: "{\"action\": \"run\", \"command\": \"cat probe.txt\"}", expected: "{\"request\":{\"action\":\"run\",\"command\":\"cat probe.txt\"}}" },
    Case { schema: ONE_OF_SCHEMA, defs: "", value: "{\"action\": \"run\", \"command\": \"cat probe.txt\"}", expected: "{\"request\":{\"action\":\"run\",\"command\":\"cat probe.txt\"}}" },
    Case { schema: ANY_OF_SCHEMA, defs: "", value: "{\"action\": \"run\", \"command\": \"cat probe.txt\"}", expected: "{\"request\":{\"action\":\"run\",\"command\":\"cat probe.txt\"}}" },
    Case { schema: STRING_OR_OBJECT_SCHEMA, defs: "", value: "{\"action\": \"run\"}", expected: "{\"request\":{\"action\":\"run\"}}" },
    Case { schema: STRING_OR_OBJECT_SCHEMA, defs: "", value: "cat probe.txt", expected: "{\"request\":\"cat probe.txt\"}" },
    Case { schema: STRING_OR_OBJECT_SCHEMA, defs: "", value: "123", expected: "{\"request\":\"123\"}" },
    Case { schema: TYPE_LIST_SCHEMA, defs: "", value: "{\"action\": \"run\"}", expected: "{\"request\":{\"action\":\"run\"}}" },
    Case { schema: TYPE_LIST_SCHEMA, defs: "", value: "null", expected: "{\"request\":null}" },
    Case { schema: NESTED_SCHEMA, defs: "", value: "{\"action\": \"run\"}", expected: "{\"request\":{\"action\":\"run\"}}" },
    Case { schema: STRING_SCHEMA, defs: "", value: "{\"action\": \"run\"}", expected: "{\"request\":\"{\\\"action\\\": \\\"run\\\"}\"}" },
    Case { schema: STRING_UNION_SCHEMA, defs: "", value: "{\"action\": \"run\"}", expected: "{\"request\":\"{\\\"action\\\": \\\"run\\\"}\"}" },
];

/// The shell tool the issue offers, with its request parameter declared by `schema`.
///
/// Upstream: `tools` (tool_union_witness.zig:55).
pub fn tools(schema: &str) -> Vec<Value> {
    tools_with(schema, "")
}

/// The shell tool with its request parameter declared by `schema`, and `defs`
/// beside the properties.
///
/// Upstream: `toolsWith` (tool_union_witness.zig:60).
pub fn tools_with(schema: &str, defs: &str) -> Vec<Value> {
    let comma = if defs.is_empty() { "" } else { "," };
    let text = concat!(
        "[{\"type\":\"function\",\"function\":{\"name\":\"shell\",",
        "\"description\":\"Run a shell command\",\"parameters\":{",
        "\"type\":\"object\",\"required\":[\"request\"],\"properties\":{\"request\":"
    )
    .to_string()
        + schema
        + "}"
        + comma
        + defs
        + "}}}]";
    serde_json::from_str(&text).expect("witness tools parse")
}

/// The reply that writes `value` into the request parameter.
///
/// Upstream: `reply` (tool_union_witness.zig:67).
pub fn reply(value: &str) -> String {
    format!(
        "<tool_call>\n<function=shell>\n<parameter=request>\n{value}\n</parameter>\n</function>\n</tool_call>"
    )
}

/// A union of a string and an integer.
///
/// Upstream: `string_or_integer_schema` (tool_union_witness.zig:72).
pub const STRING_OR_INTEGER_SCHEMA: &str = "{\"oneOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}";

/// Pydantic's discriminated union of two actions, by reference.
///
/// Upstream: `pydantic_union_schema` (tool_union_witness.zig:75).
pub const PYDANTIC_UNION_SCHEMA: &str = "{\"oneOf\":[{\"$ref\":\"#/$defs/Run\"},{\"$ref\":\"#/$defs/Poll\"}],\"discriminator\":{\"propertyName\":\"action\",\"mapping\":{\"run\":\"#/$defs/Run\",\"poll\":\"#/$defs/Poll\"}}}";

/// Pydantic's Optional[Model], by reference.
///
/// Upstream: `pydantic_optional_schema` (tool_union_witness.zig:78).
pub const PYDANTIC_OPTIONAL_SCHEMA: &str = "{\"anyOf\":[{\"$ref\":\"#/$defs/Address\"},{\"type\":\"null\"}]}";

/// A reference into the definitions of the parameters root.
///
/// Upstream: `definitions_schema` (tool_union_witness.zig:81).
pub const DEFINITIONS_SCHEMA: &str = "{\"$ref\":\"#/definitions/Thing\"}";

/// A reference that points at another reference.
///
/// Upstream: `chain_schema` (tool_union_witness.zig:84).
pub const CHAIN_SCHEMA: &str = "{\"$ref\":\"#/$defs/First\"}";

/// A reference that points back at itself.
///
/// Upstream: `cycle_schema` (tool_union_witness.zig:87).
pub const CYCLE_SCHEMA: &str = "{\"$ref\":\"#/$defs/Loop\"}";

/// The definitions the cycle points at.
///
/// Upstream: `cycle_defs` (tool_union_witness.zig:90).
pub const CYCLE_DEFS: &str = "\"$defs\":{\"Loop\":{\"$ref\":\"#/$defs/Loop\"}}";

/// A reference to a definition that is not there.
///
/// Upstream: `missing_schema` (tool_union_witness.zig:93).
pub const MISSING_SCHEMA: &str = "{\"$ref\":\"#/$defs/Missing\"}";

/// An allOf whose branches agree on an object.
///
/// Upstream: `all_of_object_schema` (tool_union_witness.zig:96).
pub const ALL_OF_OBJECT_SCHEMA: &str = "{\"allOf\":[{\"type\":\"object\"},{\"required\":[\"a\"]}]}";

/// An allOf whose branches disagree.
///
/// Upstream: `all_of_disagreeing_schema` (tool_union_witness.zig:99).
pub const ALL_OF_DISAGREEING_SCHEMA: &str = "{\"allOf\":[{\"type\":\"object\"},{\"type\":\"array\"}]}";

/// An enum of integers.
///
/// Upstream: `enum_schema` (tool_union_witness.zig:102).
pub const ENUM_SCHEMA: &str = "{\"enum\":[1,2]}";

/// A const object.
///
/// Upstream: `const_schema` (tool_union_witness.zig:105).
pub const CONST_SCHEMA: &str = "{\"const\":{\"action\":\"run\"}}";

/// An object type with a oneOf of two constraints.
///
/// Upstream: `object_with_one_of_schema` (tool_union_witness.zig:108).
pub const OBJECT_WITH_ONE_OF_SCHEMA: &str = "{\"type\":\"object\",\"oneOf\":[{\"required\":[\"a\"]},{\"required\":[\"b\"]}]}";

/// A quoted string keeps the text the model wrote, whatever the schema says.
///
/// Upstream: `quoted_cases` (tool_union_witness.zig:111).
pub const QUOTED_CASES: [Case; 3] = [
    Case { schema: STRING_SCHEMA, defs: "", value: "\"hello\"", expected: "{\"request\":\"\\\"hello\\\"\"}" },
    Case { schema: STRING_OR_OBJECT_SCHEMA, defs: "", value: "\"hello\"", expected: "{\"request\":\"\\\"hello\\\"\"}" },
    Case { schema: STRING_OR_INTEGER_SCHEMA, defs: "", value: "\"hello\"", expected: "{\"request\":\"\\\"hello\\\"\"}" },
];

/// The schemas that point at definitions of the parameters root.
///
/// Upstream: `ref_cases` (tool_union_witness.zig:118).
pub const REF_CASES: [Case; 6] = [
    Case {
        schema: PYDANTIC_UNION_SCHEMA,
        defs: "\"$defs\":{\"Run\":{\"type\":\"object\",\"properties\":{\"action\":{\"type\":\"string\",\"enum\":[\"run\"]},\"command\":{\"type\":\"string\"}},\"required\":[\"action\",\"command\"]},\"Poll\":{\"type\":\"object\",\"properties\":{\"action\":{\"type\":\"string\",\"enum\":[\"poll\"]},\"handle\":{\"type\":\"string\"}},\"required\":[\"action\",\"handle\"]}}",
        value: "{\"action\": \"run\", \"command\": \"cat probe.txt\"}",
        expected: "{\"request\":{\"action\":\"run\",\"command\":\"cat probe.txt\"}}",
    },
    Case {
        schema: PYDANTIC_OPTIONAL_SCHEMA,
        defs: "\"$defs\":{\"Address\":{\"type\":\"object\",\"properties\":{\"street\":{\"type\":\"string\"}}}}",
        value: "{\"street\": \"Main Street\"}",
        expected: "{\"request\":{\"street\":\"Main Street\"}}",
    },
    Case {
        schema: DEFINITIONS_SCHEMA,
        defs: "\"definitions\":{\"Thing\":{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"integer\"}}}}",
        value: "{\"id\": 7}",
        expected: "{\"request\":{\"id\":7}}",
    },
    Case {
        schema: CHAIN_SCHEMA,
        defs: "\"$defs\":{\"First\":{\"$ref\":\"#/$defs/Second\"},\"Second\":{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"integer\"}}}}",
        value: "{\"id\": 7}",
        expected: "{\"request\":{\"id\":7}}",
    },
    Case {
        schema: CYCLE_SCHEMA,
        defs: CYCLE_DEFS,
        value: "{\"id\": 7}",
        expected: "{\"request\":\"{\\\"id\\\": 7}\"}",
    },
    Case {
        schema: MISSING_SCHEMA,
        defs: "",
        value: "{\"id\": 7}",
        expected: "{\"request\":\"{\\\"id\\\": 7}\"}",
    },
];

/// The schemas that name their kinds through their combiners.
///
/// Upstream: `combined_cases` (tool_union_witness.zig:157).
pub const COMBINED_CASES: [Case; 5] = [
    Case { schema: ALL_OF_OBJECT_SCHEMA, defs: "", value: "{\"a\": 1}", expected: "{\"request\":{\"a\":1}}" },
    Case { schema: ALL_OF_DISAGREEING_SCHEMA, defs: "", value: "{\"a\": 1}", expected: "{\"request\":\"{\\\"a\\\": 1}\"}" },
    Case { schema: ENUM_SCHEMA, defs: "", value: "5", expected: "{\"request\":5}" },
    Case { schema: CONST_SCHEMA, defs: "", value: "{\"action\": \"run\"}", expected: "{\"request\":{\"action\":\"run\"}}" },
    Case { schema: OBJECT_WITH_ONE_OF_SCHEMA, defs: "", value: "{\"a\": 1}", expected: "{\"request\":{\"a\":1}}" },
];

/// A number and an integer union.
///
/// Upstream: `number_any_of_schema` (tool_union_witness.zig:166).
pub const NUMBER_ANY_OF_SCHEMA: &str = "{\"type\":\"number\",\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"null\"}]}";

/// A number and an integer intersection.
///
/// Upstream: `number_all_of_schema` (tool_union_witness.zig:169).
pub const NUMBER_ALL_OF_SCHEMA: &str = "{\"allOf\":[{\"type\":\"number\"},{\"type\":\"integer\"}]}";

/// The schemas where a number and an integer meet.
///
/// Upstream: `number_cases` (tool_union_witness.zig:172).
pub const NUMBER_CASES: [Case; 2] = [
    Case { schema: NUMBER_ANY_OF_SCHEMA, defs: "", value: "5", expected: "{\"request\":5}" },
    Case { schema: NUMBER_ALL_OF_SCHEMA, defs: "", value: "5", expected: "{\"request\":5}" },
];

/// A union of two constraints that name different kinds.
///
/// Upstream: `one_and_any_schema` (tool_union_witness.zig:178).
pub const ONE_AND_ANY_SCHEMA: &str = "{\"oneOf\":[{\"type\":\"object\"},{\"type\":\"string\"}],\"anyOf\":[{\"type\":\"object\"},{\"type\":\"array\"}]}";

/// A type list and an enum that disagree.
///
/// Upstream: `type_and_enum_schema` (tool_union_witness.zig:181).
pub const TYPE_AND_ENUM_SCHEMA: &str = "{\"type\":[\"object\",\"null\"],\"enum\":[null]}";

/// The schemas where every keyword constrains the value.
///
/// Upstream: `keyword_cases` (tool_union_witness.zig:184).
pub const KEYWORD_CASES: [Case; 4] = [
    Case { schema: ONE_AND_ANY_SCHEMA, defs: "", value: "[1]", expected: "{\"request\":\"[1]\"}" },
    Case { schema: ONE_AND_ANY_SCHEMA, defs: "", value: "{\"a\": 1}", expected: "{\"request\":{\"a\":1}}" },
    Case { schema: TYPE_AND_ENUM_SCHEMA, defs: "", value: "{\"a\": 1}", expected: "{\"request\":\"{\\\"a\\\": 1}\"}" },
    Case { schema: TYPE_AND_ENUM_SCHEMA, defs: "", value: "null", expected: "{\"request\":null}" },
];

/// A reference whose tilde escapes nothing.
///
/// Upstream: `bad_escape_schema` (tool_union_witness.zig:192).
pub const BAD_ESCAPE_SCHEMA: &str = "{\"$ref\":\"#/$defs/a~xb\"}";

/// A reference with a percent escape.
///
/// Upstream: `percent_escape_schema` (tool_union_witness.zig:195).
pub const PERCENT_ESCAPE_SCHEMA: &str = "{\"$ref\":\"#/$defs/a%20b\"}";

/// The definitions the two references point into.
///
/// Upstream: `pointer_defs` (tool_union_witness.zig:198).
pub const POINTER_DEFS: &str = "\"$defs\":{\"a~b\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"}}},\"a b\":{\"type\":\"object\",\"properties\":{\"y\":{\"type\":\"integer\"}}}}";

/// The schemas whose references are pointers.
///
/// Upstream: `pointer_cases` (tool_union_witness.zig:201).
pub const POINTER_CASES: [Case; 2] = [
    Case { schema: BAD_ESCAPE_SCHEMA, defs: POINTER_DEFS, value: "{\"x\": 1}", expected: "{\"request\":\"{\\\"x\\\": 1}\"}" },
    Case { schema: PERCENT_ESCAPE_SCHEMA, defs: POINTER_DEFS, value: "{\"y\": 2}", expected: "{\"request\":{\"y\":2}}" },
];

/// A reference to a definition that names no kinds.
///
/// Upstream: `free_schema` (tool_union_witness.zig:207).
pub const FREE_SCHEMA: &str = "{\"$ref\":\"#/$defs/Free\"}";

/// An object type with a reference to a definition that names no kinds.
///
/// Upstream: `typed_free_schema` (tool_union_witness.zig:210).
pub const TYPED_FREE_SCHEMA: &str = "{\"type\":\"object\",\"$ref\":\"#/$defs/Free\"}";

/// The definition that names no kinds.
///
/// Upstream: `free_defs` (tool_union_witness.zig:213).
pub const FREE_DEFS: &str = "\"$defs\":{\"Free\":{\"description\":\"anything\"}}";

/// The schemas whose reference names no kinds, and the ones that name nothing at all.
///
/// Upstream: `unconstrained_cases` (tool_union_witness.zig:216).
pub const UNCONSTRAINED_CASES: [Case; 4] = [
    Case { schema: TYPED_FREE_SCHEMA, defs: FREE_DEFS, value: "{\"a\": 1}", expected: "{\"request\":{\"a\":1}}" },
    Case { schema: FREE_SCHEMA, defs: FREE_DEFS, value: "{\"a\": 1}", expected: "{\"request\":\"{\\\"a\\\": 1}\"}" },
    Case { schema: CYCLE_SCHEMA, defs: CYCLE_DEFS, value: "{\"id\": 7}", expected: "{\"request\":\"{\\\"id\\\": 7}\"}" },
    Case { schema: MISSING_SCHEMA, defs: "", value: "{\"id\": 7}", expected: "{\"request\":\"{\\\"id\\\": 7}\"}" },
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: every witness suite's tool schemas and reply helpers build
    /// the shell tool and the XML reply the parser takes.
    #[test]
    fn witness_tools_and_replies_build() {
        let t = tools(OBJECT_SCHEMA);
        assert_eq!(t[0]["function"]["name"], "shell");
        assert_eq!(t[0]["function"]["parameters"]["properties"]["request"]["type"], "object");
        let with_defs = tools_with(
            PYDANTIC_UNION_SCHEMA,
            "\"$defs\":{\"Run\":{\"type\":\"object\"}}",
        );
        assert!(with_defs[0]["function"]["parameters"].get("$defs").is_some());
        for suite in [
            &CASES[..],
            &QUOTED_CASES[..],
            &REF_CASES[..],
            &COMBINED_CASES[..],
            &NUMBER_CASES[..],
            &KEYWORD_CASES[..],
            &POINTER_CASES[..],
            &UNCONSTRAINED_CASES[..],
        ] {
            for c in suite {
                let tools = tools_with(c.schema, c.defs);
                assert_eq!(tools.len(), 1);
                let reply = reply(c.value);
                assert!(reply.starts_with("<tool_call>"));
                assert!(reply.ends_with("</tool_call>"));
            }
        }
    }
}
