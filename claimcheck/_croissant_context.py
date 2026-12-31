"""The `@context` at the top of a Croissant file, which says what web address each key stands for.

Croissant is JSON-LD, which is JSON where every key has a web address behind it, so that two files mean the same thing
by the same word. Every Croissant file has to carry this list, also the keys that it does not use. It is the one of
Croissant 1.0 (https://docs.mlcommons.org/croissant/docs/croissant-spec-1.0.html, appendix 1) with three more keys:
`samplingRate`, which the files of `mlcroissant` have too, `containedIn` from Croissant 1.1, and `prov`.

Do not shorten it. Without `field` in the list, `mlcroissant` does not know that something is a field, checks nothing
about it, and calls the file valid. Without `@language` it ends with a KeyError.
"""

CONTEXT = {
    "@language": "en",
    "@vocab": "https://schema.org/",
    "citeAs": "cr:citeAs",
    "column": "cr:column",
    "conformsTo": "dct:conformsTo",
    "containedIn": "cr:containedIn",
    "cr": "http://mlcommons.org/croissant/",
    "rai": "http://mlcommons.org/croissant/RAI/",
    "data": {"@id": "cr:data", "@type": "@json"},
    "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "dct": "http://purl.org/dc/terms/",
    "examples": {"@id": "cr:examples", "@type": "@json"},
    "extract": "cr:extract",
    "field": "cr:field",
    "fileProperty": "cr:fileProperty",
    "fileObject": "cr:fileObject",
    "fileSet": "cr:fileSet",
    "format": "cr:format",
    "includes": "cr:includes",
    "isLiveDataset": "cr:isLiveDataset",
    "jsonPath": "cr:jsonPath",
    "key": "cr:key",
    "md5": "cr:md5",
    "parentField": "cr:parentField",
    "path": "cr:path",
    "prov": "http://www.w3.org/ns/prov#",
    "recordSet": "cr:recordSet",
    "references": "cr:references",
    "regex": "cr:regex",
    "repeated": "cr:repeated",
    "replace": "cr:replace",
    "sc": "https://schema.org/",
    "samplingRate": "cr:samplingRate",
    "separator": "cr:separator",
    "source": "cr:source",
    "subField": "cr:subField",
    "transform": "cr:transform",
}
