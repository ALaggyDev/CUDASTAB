use cuda_core::DeviceCopy;
use num_derive::{FromPrimitive, ToPrimitive};

#[repr(u8)]
#[non_exhaustive]
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq, FromPrimitive, ToPrimitive, PartialOrd, Ord)]
pub enum BiomeID {
    None = 255,

    Ocean = 0,
    Plains = 1,
    Desert = 2,
    Mountains = 3,
    Forest = 4,
    Taiga = 5,
    Swamp = 6,
    River = 7,
    NetherWastes = 8,
    TheEnd = 9,
    FrozenOcean = 10,
    FrozenRiver = 11,
    SnowyTundra = 12,
    SnowyMountains = 13,
    MushroomFields = 14,
    MushroomFieldShore = 15,
    Beach = 16,
    DesertHills = 17,
    WoodedHills = 18,
    TaigaHills = 19,
    MountainEdge = 20,
    Jungle = 21,
    JungleHills = 22,
    JungleEdge = 23,
    DeepOcean = 24,
    StoneShore = 25,
    SnowyBeach = 26,
    BirchForest = 27,
    BirchForestHills = 28,
    DarkForest = 29,
    SnowyTaiga = 30,
    SnowyTaigaHills = 31,
    GiantTreeTaiga = 32,
    GiantTreeTaigaHills = 33,
    WoodedMountains = 34,
    Savanna = 35,
    SavannaPlateau = 36,
    Badlands = 37,
    WoodedBadlandsPlateau = 38,
    BadlandsPlateau = 39,

    // 1.13
    SmallEndIslands = 40,
    EndMidlands = 41,
    EndHighlands = 42,
    EndBarrens = 43,
    WarmOcean = 44,
    LukewarmOcean = 45,
    ColdOcean = 46,
    DeepWarmOcean = 47,
    DeepLukewarmOcean = 48,
    DeepColdOcean = 49,
    DeepFrozenOcean = 50,

    // Alpha 1.2 - Beta 1.7
    SeasonalForest = 51,
    Rainforest = 52,
    Shrubland = 53,

    TheVoid = 127,

    // Mutated variants
    SunflowerPlains = 129,
    DesertLakes = 130,
    GravellyMountains = 131,
    FlowerForest = 132,
    TaigaMountains = 133,
    SwampHills = 134,
    IceSpikes = 140,
    ModifiedJungle = 149,
    ModifiedJungleEdge = 151,
    TallBirchForest = 155,
    TallBirchHills = 156,
    DarkForestHills = 157,
    SnowyTaigaMountains = 158,
    GiantSpruceTaiga = 160,
    GiantSpruceTaigaHills = 161,
    ModifiedGravellyMountains = 162,
    ShatteredSavanna = 163,
    ShatteredSavannaPlateau = 164,
    ErodedBadlands = 165,
    ModifiedWoodedBadlandsPlateau = 166,
    ModifiedBadlandsPlateau = 167,

    // 1.14
    BambooJungle = 168,
    BambooJungleHills = 169,

    // 1.16
    SoulSandValley = 170,
    CrimsonForest = 171,
    WarpedForest = 172,
    BasaltDeltas = 173,

    // 1.17
    DripstoneCaves = 174,
    LushCaves = 175,

    // 1.18
    Meadow = 177,
    Grove = 178,
    SnowySlopes = 179,
    JaggedPeaks = 180,
    FrozenPeaks = 181,
    StonyPeaks = 182,

    // 1.19
    DeepDark = 183,
    MangroveSwamp = 184,

    // 1.20
    CherryGrove = 185,

    // 1.21 Winter Drop
    PaleGarden = 186,

    // 26.2 Chaos Cubed
    SulfurCaves = 187,

    // 26.3
    DappledForest = 188,
}

macro_rules! biome_aliases {
    ($($new:ident = $old:ident),+ $(,)?) => {
        impl BiomeID {
            $(
                #[allow(non_upper_case_globals)]
                pub const $new: BiomeID = BiomeID::$old;
            )+
        }
    };
}

biome_aliases!(
    ExtremeHills = Mountains,
    Swampland = Swamp,
    Hell = NetherWastes,
    Sky = TheEnd,
    //
    IcePlains = SnowyTundra,
    IceMountains = SnowyMountains,
    ForestHills = WoodedHills,
    ExtremeHillsEdge = MountainEdge,
    //
    StoneBeach = StoneShore,
    ColdBeach = SnowyBeach,
    RoofedForest = DarkForest,
    //
    ColdTaiga = SnowyTaiga,
    ColdTaigaHills = SnowyTaigaHills,
    MegaTaiga = GiantTreeTaiga,
    MegaTaigaHills = GiantTreeTaigaHills,
    ExtremeHillsPlus = WoodedMountains,
    //
    Mesa = Badlands,
    MesaPlateauF = WoodedBadlandsPlateau,
    MesaPlateau = BadlandsPlateau,
    //
    WarmDeepOcean = DeepWarmOcean,
    LukewarmDeepOcean = DeepLukewarmOcean,
    ColdDeepOcean = DeepColdOcean,
    FrozenDeepOcean = DeepFrozenOcean,
    //
    OldGrowthBirchForest = TallBirchForest,
    OldGrowthPineTaiga = GiantSpruceTaiga,
    OldGrowthSpruceTaiga = GiantSpruceTaiga,
    SnowyPlains = SnowyTundra,
    SparseJungle = JungleEdge,
    StonyShore = StoneShore,
    WindsweptHills = Mountains,
    WindsweptForest = WoodedMountains,
    WindsweptGravellyHills = GravellyMountains,
    WindsweptSavanna = ShatteredSavanna,
    WoodedBadlands = WoodedBadlandsPlateau,
);

// cuda-oxide
unsafe impl DeviceCopy for BiomeID {}
